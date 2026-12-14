# LICOM under Slurm on DKRZ (NVIDIA) and Huan (Hygon DCU).
# 2026-12-14 — Validate the ocean RCCL transport before submitting a Slurm job.
SHELL := /bin/bash
.DEFAULT_GOAL := run
.PHONY: all run slurm simulation benchmark _submit _step _submit_benchmark _benchmark \
        _check_resources _check_grid _check_benchmark field status help install clean version

# User settings. NAMELIST may point to any independent case configuration.
default_namelist := $(or $(LICOM_NAMELIST),scripts/namelist)
NAMELIST ?= $(default_namelist)
LICOM_CPUS_PER_TASK ?= $(or $(SLURM_CPUS_PER_TASK),4)
LICOM_GPU_TYPE ?=
SHORT_DAYS ?= 1
LONG_DAYS ?= 2
ifeq ($(origin BENCHMARK_DIR),undefined)
BENCHMARK_DIR = logs/benchmark-$(SLURM_JOB_ID)
else
export BENCHMARK_DIR
endif
export SHORT_DAYS LONG_DAYS
export LICOM_NAMELIST := $(if $(filter /%,$(NAMELIST)),$(NAMELIST),$(CURDIR)/$(NAMELIST))

# Site defaults. An explicit LICOM_SITE takes precedence over cluster discovery.
goals := $(or $(MAKECMDGOALS),run)
ifneq ($(filter-out help clean version,$(goals)),)
site := $(shell LICOM_SITE="$(LICOM_SITE)" bash ./env.sh --site)
ifeq ($(site),)
$(error Set LICOM_SITE=dkrz or LICOM_SITE=huan)
endif
override LICOM_SITE := $(site)
ifeq ($(site),dkrz)
gpu_backend := cuda
gpu_partition := gpu
cpu_partition := compute
gpu_gres := gpu
site_device_limit := 4
default_account = $(if $(filter cpu,$(JAX_PLATFORMS)),mh0033,mh0033_gpu)
else
gpu_backend := rocm
gpu_partition := aidcu
cpu_partition := cpu_parallel
gpu_gres := dcu
site_device_limit := 8
endif
ifneq ($(filter simulation,$(goals)),)
override JAX_PLATFORMS := cpu
endif
JAX_PLATFORMS ?= $(gpu_backend)
ifeq ($(filter $(JAX_PLATFORMS),$(gpu_backend) cpu),)
$(error $(site) supports JAX_PLATFORMS=$(gpu_backend) or cpu)
endif
LICOM_PARTITION ?= $(if $(filter cpu,$(JAX_PLATFORMS)),$(cpu_partition),$(gpu_partition))
LICOM_ACCOUNT ?= $(or $(SBATCH_ACCOUNT),$(default_account))
LICOM_MAX_DEVICES_PER_NODE ?= $(site_device_limit)
# Re-evaluate an automatically selected interpreter after a backend or mount change.
ifneq ($(origin LICOM_PYTHON),command line)
ifeq ($(LICOM_PYTHON),$(LICOM_AUTO_PYTHON))
LICOM_PYTHON := $(shell LICOM_SITE="$(site)" JAX_PLATFORMS="$(JAX_PLATFORMS)" VENV_DIR="$(VENV_DIR)" bash ./env.sh --python)
export LICOM_AUTO_PYTHON := $(LICOM_PYTHON)
endif
else
unexport LICOM_AUTO_PYTHON
endif
endif
PYTHON := $(LICOM_PYTHON)
export LICOM_SITE JAX_PLATFORMS LICOM_PYTHON LICOM_PARTITION LICOM_ACCOUNT LICOM_GPU_TYPE LICOM_CPUS_PER_TASK LICOM_MAX_DEVICES_PER_NODE
export JAX_ENABLE_X64 ?= 1
export PYTHONUNBUFFERED := 1
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export NUMEXPR_NUM_THREADS := 1

# Read validated, named geometry for the application and the Slurm request.
ifneq ($(filter-out help clean version install native-mpi native-nccl native-rccl,$(goals)),)
layout := $(shell "$(PYTHON)" scripts/read_namelist.py --make "$(LICOM_NAMELIST)")
ifeq ($(strip $(layout)),)
$(error Could not read the layout from $(LICOM_NAMELIST))
endif
$(foreach assignment,$(layout),$(eval $(assignment)))
endif
# Match the timed ocean runs. Respect user settings and the W92 allocator.
ifeq ($(IS_OCEAN)/$(JAX_PLATFORMS),1/cuda)
export XLA_PYTHON_CLIENT_ALLOCATOR ?= default
ifeq ($(GRID_NX),768)
ifeq ($(strip $(XLA_CLIENT_MEM_FRACTION)$(XLA_PYTHON_CLIENT_MEM_FRACTION)),)
export XLA_CLIENT_MEM_FRACTION := 0.94
endif
endif
else
export XLA_PYTHON_CLIENT_ALLOCATOR ?= platform
endif
LICOM_HALO_BACKEND ?= $(or $(NAMELIST_HALO_BACKEND),jax)
export LICOM_HALO_BACKEND
# Ocean layout and transport come from the same namelist, including inside the job.
needs_rccl := $(filter native-rccl,$(goals))
ifeq ($(IS_OCEAN),1)
ifneq ($(LICOM_HALO_BACKEND),$(NAMELIST_HALO_BACKEND))
$(error LICOM_HALO_BACKEND=$(LICOM_HALO_BACKEND) conflicts with ocean [gpu_mesh] halo_backend=$(NAMELIST_HALO_BACKEND))
endif
needs_rccl += $(filter rccl,$(LICOM_HALO_BACKEND))
endif
ifneq ($(strip $(needs_rccl)),)
ifneq ($(site)/$(JAX_PLATFORMS),huan/rocm)
$(error RCCL requires LICOM_SITE=huan and JAX_PLATFORMS=rocm)
endif
endif
slurm_mpi := $(if $(filter mpi,$(LICOM_HALO_BACKEND)),pmix_v3,none)
field_file = field/duogrid_C$(GRID_NX).npz
ifeq ($(site),dkrz)
coordinator_port = $(if $(filter-out 1,$(RANKS)),--resv-ports=1)
endif
node_resources = --nodes=$(NODES) --cpus-per-task=$(LICOM_CPUS_PER_TASK)
ifneq ($(JAX_PLATFORMS),cpu)
node_resources += --gres=$(gpu_gres):$(if $(LICOM_GPU_TYPE),$(LICOM_GPU_TYPE):)$(DEVICES_PER_NODE)
endif
model_resources = $(node_resources) --ntasks=$(RANKS) --ntasks-per-node=$(RANKS_PER_NODE)
# Reserve one task per device. Each benchmark layout starts its own model step.
benchmark_resources = $(node_resources) --ntasks=$(DEVICES) --ntasks-per-node=$(DEVICES_PER_NODE)
sbatch_options = --partition="$(LICOM_PARTITION)" $(if $(LICOM_ACCOUNT),--account="$(LICOM_ACCOUNT)") \
                 --chdir="$(CURDIR)" --output="logs/licom-%j.out" --export=ALL

# JAX requires the same GPU topology on every host. Levante's gpu partition
# contains both 40 GB and 80 GB A100s. Slurm's matching OR chooses one type.
ifeq ($(site)/$(LICOM_PARTITION)/$(JAX_PLATFORMS),dkrz/gpu/cuda)
ifeq ($(IS_OCEAN)/$(GRID_NX),1/768)
ifeq ($(strip $(LICOM_GPU_TYPE)$(SBATCH_CONSTRAINT)),)
sbatch_options += --constraint=a100_80
endif
else
ifneq ($(filter-out 1,$(NODES)),)
ifeq ($(strip $(LICOM_GPU_TYPE)$(SBATCH_CONSTRAINT)),)
sbatch_options += --constraint='[a100_40|a100_80]'
endif
endif
endif
endif

# The batch shell invokes make in the project; every model task loads its site's environment.
all slurm simulation: run
ifeq ($(strip $(SLURM_JOB_ID)),)
run: _submit
benchmark: _submit_benchmark
else
run: _step
benchmark: _benchmark
endif

_check_resources:
ifneq ($(IS_OCEAN),1)
	@case "$(LICOM_HALO_BACKEND)" in jax|mpi|nccl) ;; *) echo "Unknown LICOM_HALO_BACKEND" >&2; exit 1 ;; esac
endif
ifneq ($(LICOM_HALO_BACKEND),jax)
ifneq ($(LICOM_HALO_BACKEND),rccl)
	@test "$(JAX_PLATFORMS)" = cuda || { echo "Native halo requires NVIDIA CUDA." >&2; exit 1; }
endif
	@test -r src/native_halo/liblicom_$(LICOM_HALO_BACKEND).so || \
	    { echo "Build the backend with make native-$(LICOM_HALO_BACKEND)." >&2; exit 1; }
ifeq ($(LICOM_HALO_BACKEND),mpi)
	@test "$(RANKS)" = "$(DEVICES)" || { echo "MPI halo requires one process per GPU." >&2; exit 1; }
endif
endif
ifneq ($(JAX_PLATFORMS),cpu)
	@test $(DEVICES_PER_NODE) -le $(LICOM_MAX_DEVICES_PER_NODE) || \
	    { echo "$(site) has up to $(LICOM_MAX_DEVICES_PER_NODE) devices/node; the namelist requests $(DEVICES_PER_NODE)." >&2; exit 1; }
endif
	@test -z "$$SLURM_JOB_NUM_NODES" || test $(NODES) -le "$$SLURM_JOB_NUM_NODES" || \
	    { echo "Requested $(NODES) nodes, allocation has $$SLURM_JOB_NUM_NODES." >&2; exit 1; }

_check_grid:
ifneq ($(IS_OCEAN),1)
	@test -r "$(field_file)" || { echo "Missing $(field_file). Run make field NAMELIST='$(NAMELIST)'." >&2; exit 1; }
endif

_submit: _check_resources
	@mkdir -p logs
	sbatch $(sbatch_options) $(model_resources) --job-name=licom_jax \
	    --wrap='exec env -u MAKEFLAGS -u MFLAGS make _step'

_check_benchmark:
ifneq ($(IS_OCEAN),1)
	@test "$(LICOM_HALO_BACKEND)" != mpi || { echo "This layout benchmark includes a single process driving all GPUs. MPI halo requires one process per GPU." >&2; exit 1; }
	@test "$(JAX_PLATFORMS)" != cpu && test $(NODES) -eq 1 && test $(DEVICES) -ge 2 || \
	    { echo "The benchmark requires one node and at least two GPUs; check node, pdev, px and py in $(NAMELIST)." >&2; exit 1; }
endif

ifeq ($(IS_OCEAN),1)
benchmark_resources = $(model_resources)
endif
_submit_benchmark: _check_resources _check_benchmark
	@mkdir -p logs
	sbatch $(sbatch_options) $(benchmark_resources) --job-name=licom_bench \
	    --wrap='exec env -u MAKEFLAGS -u MFLAGS make _benchmark'

ifeq ($(JAX_PLATFORMS),cpu)
_step: export XLA_FLAGS := $(strip $(XLA_FLAGS) --xla_force_host_platform_device_count=$(DEVICES_PER_RANK))
endif
_step: export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH))
_step: _check_resources _check_grid
	srun --mpi=$(slurm_mpi) $(coordinator_port) --exact --kill-on-bad-exit=1 --distribution=block:block $(model_resources) \
	    bash -c 'source ./env.sh && exec "$$LICOM_PYTHON" -u src/licom/main.py'

ifeq ($(IS_OCEAN),1)
export BENCHMARK_DIR
ocean_benchmark_modes := --modes resident loop --max-error 0
ifeq ($(GRID_NX)/$(DEVICES)/$(JAX_PLATFORMS),768/1/cuda)
# A single 80 GB GPU cannot hold the C768 stage temporaries in resident mode.
ocean_benchmark_modes := --modes loop
endif
_benchmark: export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH))
_benchmark: _check_resources _check_benchmark
	@mkdir -p "$(BENCHMARK_DIR)"
	srun --mpi=none --exact --kill-on-bad-exit=1 $(model_resources) \
	    bash -c 'source ./env.sh && exec "$$LICOM_PYTHON" -u scripts/bench_ocean.py --namelist "$$LICOM_NAMELIST" $(ocean_benchmark_modes) --steps 12 --samples 3 --output "$$BENCHMARK_DIR/ocean.json"'
else
_benchmark: _check_resources _check_benchmark _check_grid
	source ./env.sh && "$(PYTHON)" scripts/benchmark.py --namelist "$(NAMELIST)" \
	    --short-days "$(SHORT_DAYS)" --long-days "$(LONG_DAYS)" --output "$(BENCHMARK_DIR)"
endif

.PHONY: native-mpi native-nccl native-rccl
native-mpi native-nccl:
	@test "$(site)" = dkrz || { echo "Native halo build requires the DKRZ CUDA environment." >&2; exit 1; }
	export LICOM_HALO_BACKEND=$(@:native-%=%) && source ./env.sh && bash src/native_halo/build.sh "$$LICOM_HALO_BACKEND"

native-rccl:
	export LICOM_HALO_BACKEND=rccl && source ./env.sh && bash src/native_halo/build.sh rccl

field:
	@mkdir -p field
	source ./env.sh && cd field && "$$LICOM_PYTHON" ../src/initial_field/main.py --nx $(GRID_NX)
	@test -s "$(field_file)"

status:
	@echo "Namelist $(LICOM_NAMELIST), halo backend $(LICOM_HALO_BACKEND)"
	@echo "C$(GRID_NX), mesh (tile,x,y)=($(MESH_PDEV),$(MESH_PX),$(MESH_PY)); $(DEVICES) devices"
	@echo "$(site) / $(LICOM_PARTITION) / $(JAX_PLATFORMS): $(model_resources)"
	@source ./env.sh && "$$LICOM_PYTHON" -c 'import sys, jax; print(sys.executable, sys.version.split()[0], "JAX", jax.__version__)'

help:
	@echo "make run | slurm      Submit a model job, or start a step in the current allocation"
	@echo "make benchmark        Compare layouts in the same allocation (SHORT_DAYS=1 LONG_DAYS=2)"
	@echo "make native-mpi | native-nccl   Build an optional CUDA halo transport"
	@echo "make native-rccl      Build Huan ROCm ocean halo (2, 3 or 6 DCUs)"
	@echo "make simulation       Run the namelist layout on logical CPU devices"
	@echo "make field | status   Generate the grid or inspect the configuration"
	@echo "Set LICOM_SITE=dkrz|huan to override detection. Override NAMELIST or LICOM_* per job."

VENV_DIR ?= $(CURDIR)/.venv
UV ?= /sw/bin/uv
BASE_PYTHON ?= /sw/spack-levante/python-3.12.9-2dd4cn/bin/python3
JAX_VERSION ?= 0.12.1
install:
ifeq ($(site),dkrz)
	@test -x "$(VENV_DIR)/bin/python" || "$(UV)" venv --python "$(BASE_PYTHON)" "$(VENV_DIR)"
	"$(UV)" pip install --python "$(VENV_DIR)/bin/python" 'jax[cuda12]==$(JAX_VERSION)' netCDF4
else
	@source ./env.sh && "$$LICOM_PYTHON" -c 'import jax; print("Site JAX", jax.__version__)'
endif

clean:
	$(RM) -r .cache
	find src scripts -type d -name __pycache__ -prune -exec rm -r {} +

version:
	@echo "LICOM 0.2.0 (JAX-native)"
