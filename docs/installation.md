# Installation

## Install

PocketVina requires Python 3.12 or later, pandas 3.1.2 or later and PyArrow 23 or later.
Pip installs the Open Babel bindings from `openbabel-wheel`. Avoid mixing it with the
`openbabel` distribution in the same environment because they share files.

Install PocketVina from PyPI in a new conda environment:

```bash
conda create -n pocketvina -c conda-forge python=3.12 "openjdk>=17,<26" -y
conda activate pocketvina
pip install pocketvina
```

This installs PocketVina with everything it uses, including the docking engine. P2Rank, the pocket finder, is
downloaded into `~/.cache/pocketvina` at the first run. Java 17 to 25 is needed for P2Rank.

### From source

To use the latest code, or to have the example files of the [quick start](quickstart.md), install from the repository:

```bash
git clone https://github.com/BIMSBbioinfo/PocketVina
cd PocketVina
conda create -n pocketvina -c conda-forge python=3.12 "openjdk>=17,<26" -y
conda activate pocketvina
pip install .
```

If you are upgrading from PocketVina 0.1, run `pip uninstall pocketvina-gpu` first. See [Migrating from PocketVina 0.1](migrating.md).

## Requirements

For an AMD GPU, see [experimental AMD support](#experimental-amd-support-in-the-native-engine).
The default NVIDIA workflow needs the following components.

- Linux on x86_64 with an NVIDIA GPU and its driver. The CUDA toolkit is not needed.
- The OpenCL loader `libOpenCL.so.1`, from the package `ocl-icd-libopencl1` on Debian and Ubuntu.
- The file `/etc/OpenCL/vendors/nvidia.icd`, which points OpenCL to the NVIDIA driver.
- Python 3.12, 3.13 or 3.14.
- Java 17 to 25, for P2Rank. Java 26 and later are too new for it.
- For the prebuilt engine, Ubuntu 22.04, Debian 12, RHEL 9 or a newer system. Google Colab works. On older systems,
  use the [conda packages](#conda-packages) or [build the engine](#building-the-engine).

`clinfo -l`, from the package `clinfo`, must list an NVIDIA platform. If it lists none while `nvidia-smi` works,
create the ICD file:

```bash
sudo mkdir -p /etc/OpenCL/vendors
echo libnvidia-opencl.so.1 | sudo tee /etc/OpenCL/vendors/nvidia.icd
```

## Check the installation

These commands show whether PocketVina, P2Rank, Java and the GPU are ready.

The version of PocketVina:

```bash
pocketvina --version
```

The P2Rank and Java that a run uses:

```bash
pocketvina setup p2rank --check
```

The NVIDIA GPUs and their driver:

```bash
nvidia-smi
```

OpenCL must list the NVIDIA GPUs too:

```bash
clinfo -l
```

The first run on a GPU compiles the engine's GPU code. This takes a few seconds, once.

## Google Colab

Open the
[Colab notebook](https://colab.research.google.com/github/BIMSBbioinfo/PocketVina/blob/main/notebooks/quickstart_colab.ipynb).
Choose **Runtime → Change runtime type → T4 GPU**, then **Run all**. The first cell installs Java, OpenCL,
PocketVina and P2Rank. After a runtime restart, it skips the steps that are done.
If the prebuilt engine cannot run or you pass ``build=True`` to ``colab_setup.setup``, Colab
uses the [static Boost build](#building-the-engine).

## Docker

The image holds PocketVina, Java, OpenCL, P2Rank and the web UI. The host needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

Build the image in the folder of the repository:

```bash
cd PocketVina
docker build --network=host -t pocketvina .
```

Check that it runs. This prints the help of `pocketvina`:

```bash
docker run --gpus all --rm pocketvina pocketvina --help
```

Dock the examples of the checkout. The results are written into the current folder:

```bash
docker run --gpus all --rm -v "$PWD:/work" -w /work pocketvina \
    pocketvina dock --proteins example/proteins --ligands example/ligands.txt --out results --top-pockets 2
```

Start the web UI on port 7860 (see `app/README.md`):

```bash
docker run --gpus all -it -p 7860:7860 pocketvina python3 app/app.py
```

## pip without conda

You can also install PocketVina into a plain virtual environment:

```bash
python -m venv .venv && source .venv/bin/activate
pip install pocketvina
```

Java 17 to 25 must then come from your system. This shows the Java and P2Rank that a run uses:

```bash
pocketvina setup p2rank --check
```

You can add optional extras, for example with `pip install ".[meeko]"`. The extras are `meeko` for ligands prepared
with Meeko, `app` for the web UI in `app/`, `dev` for the tests and `docs` for these pages.

## conda packages

There is no conda channel with PocketVina yet. Build the packages from `recipe/` with
[rattler-build](https://github.com/prefix-dev/rattler-build) and install them from the local folder:

```bash
conda create -n build-tools -c conda-forge rattler-build
conda activate build-tools
cd PocketVina
rattler-build build --recipe recipe/ --output-dir "$HOME/pocketvina-conda"
conda create -n pocketvina -c "$HOME/pocketvina-conda" -c conda-forge pocketvina ocl-icd-system
conda activate pocketvina
```

- The engine is built with conda-forge's libraries, so it also runs on older systems.
- The conda packages need Python 3.12 or later and use conda-forge’s Open Babel.
- Do not run `pip install .` in this environment. It would replace the conda packages.
- Start Python outside the `PocketVina` folder. Inside it, `import pocketvina` loads the checkout, not the package.
- pixi skips a setup step of `ocl-icd-system`. There, set `OCL_ICD_VENDORS=/etc/OpenCL/vendors`.

`recipe/README.md` has the details.

## Building the engine

The pip package ships the prebuilt engine `pocketvina/PocketVina-GPU`. To compile a local replacement
on Ubuntu with a C++17 compiler, GNU Make, wget, tar, sha256sum and the OpenCL development headers
and loader (`ocl-icd-opencl-dev`), run these commands from the repository root.

```bash
make -C pocketvina boost
make -C pocketvina OPENCL_ROOT=/usr
```

The first command downloads [Boost 1.93.0](https://www.boost.org/releases/1.93.0/), verifies
the archive's SHA-256 digest before extraction, and builds static Program_options and Filesystem
libraries in `pocketvina/boost_1_93_0`. It reuses a complete installation. Set `BOOST_JOBS` to change
the default of two parallel build jobs. Plain `make` does not download anything.

To use an installed Boost instead, pass its prefix as `BOOST_ROOT`. For example, with conda-forge's
compiler, Boost and OpenCL, run the following before installing the checkout.

```bash
conda create -n pocketvina-src -c conda-forge python=3.12 cxx-compiler make libboost-devel \
    ocl-icd ocl-icd-system opencl-headers "openjdk>=17,<26"
conda activate pocketvina-src
cd PocketVina
make -C pocketvina BOOST_ROOT="$CONDA_PREFIX" OPENCL_ROOT="$CONDA_PREFIX"
pip install .
```

- The engine uses Boost.Program_options and Boost.Filesystem. The build links Boost.System when its library
  is present. Boost.Thread is no longer required. The standard C++ thread support remains enabled.
- The Makefile also reads `PREFIX`, `CXX`, `CXXFLAGS` and `LDFLAGS`. `make -C pocketvina print` shows its settings.
- `make -C pocketvina install PREFIX=<prefix>` installs the engine as `<prefix>/bin/pocketvina-engine`.

PocketVina looks for the engine in this order:

1. `$POCKETVINA_ENGINE`, a path or a command name
2. the binary in the package, `pocketvina/PocketVina-GPU`
3. `pocketvina-engine` on `PATH` or next to the Python interpreter

### OpenCL grid limits

The native engine supports 2 to 200 points on each axis in one build.
Remove the old `DOCKING_BOX_SIZE` override from build commands. Grid storage
uses the actual point counts. A 55 × 55 × 55 grid with 17 types uses
90,508,000 bytes for values and 1,300 bytes for metadata. At 200³ the values
alone require one 4,352,000,000-byte allocation. The relation table stores
up to 20,000 rows of up to 20,000 atom indices each. For R rows and K indices
it needs 4 × (R + 1 + K) bytes. Device memory limits still apply.

The point count is `ceil(size / 0.375) + 1` on each axis, including both endpoints.
The engine rounds only the number of work-items up to a multiple of four.
Extra work-items return before reading or writing grid data. For large builds,
recompute results from earlier engines if any axis exceeded 128 points
(47.625 Å). Earlier engines could leave part of the grid uncomputed.

### Reuse a native OpenCL context

Run several NVIDIA configurations in one process from the checkout root.
Give each configuration its own output directory and set an explicit seed
for reproducible runs.

```bash
POCKETVINA_KERNEL_SRC="$PWD/pocketvina" ./pocketvina/PocketVina-GPU --batch-config first.txt second.txt
```

Use this option on its own. Jobs run in order on one device and share only
the context. Queues, program handles, models and device buffers are per job.
The first unsuccessful job stops the batch. Earlier completed outputs remain.
The Python workflow still runs each configuration in its own process.

NVIDIA reports unsupported inputs by name and continues with supported ones.
A batch with no supported inputs fails. AMD stops on the first unsupported
parsed input. Unexpected exceptions, device failures and output write errors
stop the invocation. Output files are staged in the destination directory
and the PDBQT file is published last.

The host assembles each OpenCL program in memory with its shared header.
Keep the engine and kernel files from the same build together. Cache entries
are checked against the assembled source and build options before reuse.

### Profile a native run

Add `--profile` to an existing native command. From the
checkout root, with your own `run.txt` engine configuration, run these commands.

```bash
POCKETVINA_KERNEL_SRC="$PWD/pocketvina" ./pocketvina/PocketVina-GPU --config run.txt --profile 2>profile.log
python3 tools/summarize_profile.py profile.log
```

Use a separate log for each invocation. The option is off by default and belongs to
the native executable. It enables profiling on the OpenCL queue. The engine writes
diagnostics to standard error without creating a timing file or changing result files.
The summary script needs only Python's standard library.

Each line prefixed `PocketVina profile JSON: ` carries one schema 1 record. The header
gives the engine version, seed, lane count and input count. The device record identifies
the GPU, driver and whether programs came from source or cached binaries. A phase's
`ligand` is the zero-based index after parsing, or `-1` for batch work.

- `host_steady` measures wall time in nanoseconds using a monotonic clock. Phases cover
  parsing, batch setup, context and program setup, preparation, waits, conversion,
  refinement and output. Waits include time spent on the device.
- `opencl_device` records queued, submitted, started and ended timestamps in nanoseconds.
  Command duration is end minus start. Transfers, fills, the grid and search are timed
  separately. Each AMD search command reports its own lane offset and count.
- An unavailable measurement, reversed timestamp or failed command has a null duration.
  The summary counts each status and leaves a phase total null if any sample is missing.

For grid setup, `fill_grids` clears the active payload and `upload_grids`
writes the settings and 17 grid headers.
Earlier profiles used `upload_grids` for the whole buffer. Compare the host
phase `grid_prepare_upload_wait` across these versions.

The completion record gives elapsed wall time from input parsing through output,
including diagnostic overhead, and the number of preceding records. The summary
rejects interrupted or mixed streams. Completion means the invocation returned
normally. Check the engine exit code and per-input diagnostics for failures.
Host and device clocks have different origins and their intervals overlap. Keep their
totals separate. Compare timings under the same cache and device conditions.

### List visible OpenCL GPUs

Run the following command on its own.

```bash
./pocketvina/PocketVina-GPU --list-devices
```

The command prints JSON with `schema_version` 1 and a `devices` array. It queries every
visible OpenCL platform without loading a configuration or running a kernel. An empty
array means no GPU was reported. Discovery errors go to standard error and return a
nonzero exit code.

Each entry gives the platform and device names, vendor ID, driver, availability,
compiler and memory limits. `vendor_family` uses the device vendor ID even when a
platform such as Mesa Rusticl serves several vendors. `opencl_c` is the default
language version. `opencl_c_versions` lists the versions reported by newer drivers.
The PCI address and UUID are `null` when unavailable. The platform and device indices
are local to this listing and may change between runs.

For a Mesa installation with the radeonsi driver, you can enable Rusticl for this command only.

```bash
RUSTICL_ENABLE=radeonsi ./pocketvina/PocketVina-GPU --list-devices
```

### Experimental AMD support in the native engine

NVIDIA remains the default. AMD support is experimental. To use a different
engine, set `POCKETVINA_ENGINE` to its executable. If you used `make install`, the engine and kernel sources
are discovered together under the same prefix.

To check an AMD GPU, run the source-built engine from the directory containing
`OpenCL/` or set `POCKETVINA_KERNEL_SRC` to that directory.

```bash
POCKETVINA_KERNEL_SRC="$PWD/pocketvina" ./pocketvina/PocketVina-GPU --check-opencl amd
```

This checks buffer limits, builds both kernels from source and creates their
entry points. It does not launch a search or verify accuracy. The compiler must
support OpenCL C 3.0. Compilation can take several minutes and use several GB
of host memory. Actual buffer sizes are checked again for each job.

The selector `amd` requires exactly one visible AMD GPU. With multiple devices,
use `pci:ADDRESS` or `uuid:UUID` with the exact value from `--list-devices`.
If multiple drivers expose the same identifier, restrict the visible drivers.
An unavailable or ambiguous selection fails without switching GPUs.

For experimental native runs, pass `--opencl-device amd` or the same explicit
identifier on the command line. Both GPU paths use RILC. The legacy `rilc_bfgs=1` option is accepted for compatibility.
AMD builds bypass the engine binary cache. AMD stability and numerical
agreement with NVIDIA still require hardware testing.

#### AMD memory and timeouts

The Linux engine checks the largest allocation and the total buffers live
during grid construction and search against the device limits. Global memory
is a capacity reported by the driver. Other processes may already be using it.
The host estimate includes staging buffers and CPU grids. On a shared-memory
GPU, or when the driver cannot identify the memory type, it also includes
the device buffers.

The engine uses the lowest of Linux `MemAvailable` and the remaining memory
under each visible cgroup memory limit. It requires the estimated allocations
plus 2 GiB of headroom before starting. It checks again after compilation,
before allocations and between search commands. Unreadable limits or too
little memory stop the run. These checks are snapshots. Compiler and driver
allocations can change between checks.

Only one AMD engine at a time can hold the lock in
`$XDG_CACHE_HOME/pocketvina/amd-engine.lock` (default
`~/.cache/pocketvina/amd-engine.lock`). This includes `--check-opencl`.
A second process using that cache fails immediately. The lock is released
on process exit. Leave the file in place. Separate user caches and unrelated
applications can still compete for memory.

Search commands start with at most 64 lanes. Their size adapts to the preceding
command duration, targeting one second while keeping the 64-lane ceiling and
all requested work. Even one lane can exceed a driver timeout. Missing or
non-finite lane output aborts the run. Do not raise driver timeouts to work
around a failure.

## Troubleshooting

### The engine finds no GPU

The engine stops with `CL_PLATFORM_NOT_FOUND_KHR` when OpenCL does not see the NVIDIA driver. Check these causes:

- `OCL_ICD_VENDORS` is set. Run `unset OCL_ICD_VENDORS` and remove the line from `~/.bashrc`.
- `clinfo -l` lists no GPU. Create `/etc/OpenCL/vendors/nvidia.icd` as shown under [Requirements](#requirements).
- conda's OpenCL loader `ocl-icd` is installed without `ocl-icd-system`. Install `ocl-icd-system`.
- In Docker, the container was started without `--gpus all` or without the NVIDIA Container Toolkit.

### GLIBC_2.34 not found

The message `version 'GLIBC_2.34' not found`, or `GLIBCXX_3.4.29`, means that your system is older than the
prebuilt engine needs. Use the [conda packages](#conda-packages) or [build the engine](#building-the-engine).

### P2Rank does not start

P2Rank needs Java 17 to 25. It runs `$JAVA_HOME/bin/java` if `JAVA_HOME` is set, and `java` on `PATH`
otherwise. Install Java with `conda install -c conda-forge "openjdk>=17,<26"`, or load a Java module.
A newer Java stops P2Rank with `Unsupported class file major version`.
`pocketvina setup p2rank --check` shows which Java a run uses.

### No internet on the compute nodes

Run `pocketvina setup p2rank` once on a login node. See [HPC and SLURM](hpc.md).

See the [FAQ](faq.md) for more answers.
