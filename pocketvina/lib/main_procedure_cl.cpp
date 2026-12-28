// Modified by the PocketVina authors.
#include "cache.h"
#include "wrapcl.h"
#include "monte_carlo.h"
#include "coords.h"
#include "mutate.h"
#include "quasi_newton.h"
#include "parallel_mc.h"
#include "szv_grid.h"
#include "opencl_grid.h"
#include "opencl_memory.h"
#include "compute/relations.h"
#include "opencl_input.h"
#include "opencl_source.h"
#include "opencl_session.h"
#include "opencl_mutation.h"
#include "opencl_progress.h"
#include "opencl_profile.h"
#include "opencl_resources.h"
#include "opencl_results.h"
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#include <memory>
#include "amd_memory.h"
#include "amd_opencl.h"
#include "main_procedure_cl.h"

#include "commonMacros.h"
#include "wrapcl.h"
#include "random.h"
#include <iostream>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <iomanip>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <system_error>
#include <experimental/filesystem>

#include <stdio.h>

using namespace std;

/**************************************************************************/
/*************************    OpenCL kernel cache    **********************/
/**************************************************************************/
// <opencl_binary_path>/Kernel{1,2}_Opt.bin are loaded when both exist and the driver accepts them; otherwise both
// kernels are built from the sources under $POCKETVINA_KERNEL_SRC (default ".": OpenCL/src/kernels/*.cl and
// OpenCL/inc) and saved there, unless that is the working directory or inside the kernel source directory.
// Building the engine with -DBUILD_KERNEL_FROM_SOURCE always rebuilds.

static const char* const kernel_binary_names[2] = { "Kernel1_Opt.bin", "Kernel2_Opt.bin" };

static bool is_regular_file(const std::string& path) {
	std::error_code ec;
	return std::experimental::filesystem::is_regular_file(path, ec);
}

// True if path is root or inside it; a path that does not exist yet is judged by its nearest existing parent.
static bool is_inside(const std::string& path, const std::string& root) {
	namespace fs = std::experimental::filesystem;
	std::error_code ec;
	fs::path p = fs::absolute(path);
	while (!fs::exists(p, ec) && p.has_relative_path()) p = p.parent_path();
	const fs::path a = fs::canonical(p, ec);
	if (ec) return false;
	const fs::path b = fs::canonical(root, ec);
	if (ec) return false;
	fs::path::const_iterator ia = a.begin();
	for (fs::path::const_iterator ib = b.begin(); ib != b.end(); ++ib, ++ia)
		if (ia == a.end() || *ia != *ib) return false;
	return true;
}

// A rejected entry is recoverable. Keep the specific reason and rebuild the pair.
static cl_program load_program_binary(cl_context context, cl_device_id* devices, const std::string& path, const std::string& prefix) {
	try {
		return SetupBuildProgramWithBinary(context, devices, path.c_str(), prefix);
	} catch (const opencl_host::Error& e) {
		std::fprintf(stderr, "\nCannot load OpenCL binary %s: %s\n", path.c_str(), e.what());
		return nullptr;
	}
}

static void build_program_from_source(cl_program& program, cl_context context, cl_device_id* devices, const std::string& source, bool amd) {
	const char* source_ptr = source.c_str();
	size_t source_size = source.size();
	cl_int err;
	program = clCreateProgramWithSource(context, 1, &source_ptr, &source_size, &err);
	checkErr(err, "clCreateProgramWithSource");
	SetupBuildProgramWithSource(program, devices, amd);
}

// Written through "<name>.tmp-<host>-<pid>" + rename(), so concurrent engines never read a partial file.
static bool save_program_binary(cl_program program, const std::string& path, const std::string& prefix) {
	cl_uint num_devices = 0;
	cl_int err = clGetProgramInfo(program, CL_PROGRAM_NUM_DEVICES, sizeof(cl_uint), &num_devices, NULL);
	if (err != CL_SUCCESS || num_devices == 0) return false;
	std::vector<size_t> sizes(num_devices, 0);
	err = clGetProgramInfo(program, CL_PROGRAM_BINARY_SIZES, sizeof(size_t) * num_devices, sizes.data(), NULL);
	if (err != CL_SUCCESS || sizes[0] == 0) return false;
	std::vector<std::vector<unsigned char> > binaries(num_devices);
	std::vector<unsigned char*> pointers(num_devices);
	for (cl_uint i = 0; i < num_devices; i++) {
		binaries[i].resize(sizes[i] > 0 ? sizes[i] : 1);
		pointers[i] = binaries[i].data();
	}
	err = clGetProgramInfo(program, CL_PROGRAM_BINARIES, sizeof(unsigned char*) * num_devices, pointers.data(), NULL);
	if (err != CL_SUCCESS) return false;

	char host[256] = "host";
	gethostname(host, sizeof(host) - 1);
	host[sizeof(host) - 1] = '\0';
	const std::string tmp_path = path + ".tmp-" + host + "-" + std::to_string((long)getpid());
	FILE* fp = fopen(tmp_path.c_str(), "wb");
	if (fp == NULL) return false;
	bool ok = fwrite(prefix.data(), 1, prefix.size(), fp) == prefix.size() &&
		      fwrite(pointers[0], 1, sizes[0], fp) == sizes[0];
	ok = (fclose(fp) == 0) && ok;
	ok = ok && std::rename(tmp_path.c_str(), path.c_str()) == 0;
	if (!ok) std::remove(tmp_path.c_str());
	return ok;
}

static bool setup_kernel_programs(cl_program programs[2], cl_context context, cl_device_id* devices,
								  const std::string& binary_dir, bool amd) {
	const std::string dir = binary_dir.empty() ? std::string(".") : binary_dir;
	const std::string paths[2] = { dir + "/" + kernel_binary_names[0], dir + "/" + kernel_binary_names[1] };
#ifdef BUILD_KERNEL_FROM_SOURCE
	const bool always_rebuild = true;
#else
	const bool always_rebuild = false;
#endif
	const char* src_env = getenv("POCKETVINA_KERNEL_SRC");
	const std::string src_root = (src_env != NULL && src_env[0] != '\0') ? std::string(src_env) : std::string(".");
	// A manual cache directory can outlive a kernel ABI or build-option change.
	const std::string source[] = {opencl_host::assemble_source(src_root, opencl_host::kernel1_sources),
								  opencl_host::assemble_source(src_root, opencl_host::kernel2_sources)};
	std::string prefix[2];
	for (int i = 0; i < 2; ++i)
		prefix[i] = "PocketVina OpenCL 1\n" + OpenCLBuildOptions(amd) + '\n' +
					std::to_string(source[i].size()) + '\n' + source[i];
	const bool use_cache = !amd && !always_rebuild;
	const bool first = use_cache && is_regular_file(paths[0]);
	const bool second = use_cache && is_regular_file(paths[1]);
	if (first != second)
		std::fprintf(stderr, "\nIncomplete OpenCL cache: missing or unreadable file %s\n", paths[first ? 1 : 0].c_str());
	if (first && second) {
		programs[0] = load_program_binary(context, devices, paths[0], prefix[0]);
		programs[1] = programs[0] != NULL ? load_program_binary(context, devices, paths[1], prefix[1]) : NULL;
		if (programs[0] != NULL && programs[1] != NULL) {
			printf("\nLoaded OpenCL kernels from %s", dir.c_str()); fflush(stdout);
			return true;
		}
		if (programs[0] != NULL) clReleaseProgram(programs[0]);
		programs[0] = nullptr;
		printf("\nCannot load the OpenCL kernels in %s, rebuilding them",
			   dir.c_str()); fflush(stdout);
	}

	namespace fs = std::experimental::filesystem;
	// Never write into the working directory (an opencl_binary_path left at its default "." means "no cache") nor
	// into the kernel source tree, i.e. the package: old configs name its shipped QuickVina2-GPU-2-1 kernels.
	const char* not_saved = NULL;
	std::error_code ec, ec_cwd;
	const fs::path cwd = fs::current_path(ec_cwd);
	if (amd)
		not_saved = "is disabled for experimental AMD builds";
	else if (fs::equivalent(dir, cwd, ec_cwd))
		not_saved = "is the working directory";
	else if (is_inside(dir, src_root))
		not_saved = "is inside the kernel source directory";
	else
		fs::create_directories(dir, ec);
	bool saved = not_saved == NULL;

	for (int i = 0; i < 2; i++) {
		printf(i == 0 ? "\n\nBuild kernel %d from source" : "\nBuild kernel %d from source", i + 1); fflush(stdout);
		build_program_from_source(programs[i], context, devices, source[i], amd);
		if (not_saved == NULL) saved = save_program_binary(programs[i], paths[i], prefix[i]) && saved;
	}
	if (not_saved != NULL)
		printf("\nOpenCL kernels not saved: opencl_binary_path %s", not_saved);
	else if (saved)
		printf("\nSaved OpenCL kernels to %s", dir.c_str());
	else
		printf("\nWarning: cannot save the OpenCL kernels to %s, they will be rebuilt next time", dir.c_str());
	fflush(stdout);
	return false;
}

// The diagnostic and the search use the same context, build flags and entry points.
struct EngineKernels {
	EngineKernels() = default;
	EngineKernels(const EngineKernels&) = delete;
	EngineKernels& operator=(const EngineKernels&) = delete;

	cl_context context{};
	cl_command_queue queue{};
	cl_program programs[2]{};
	cl_kernel kernels[2]{};
	size_t wi_sizes[3]{};

	std::unique_ptr<amd_opencl::Reservation> reservation;
	compute::MemoryPlan plan{};

	void initialize(opencl_host::Session& session, OpenCLTarget target, const std::string& binary_dir, size_t lanes, opencl_host::Profile& profile,
					size_t cpu_grid = 0, size_t payload = 0, size_t relations = 0) {
		auto start = profile.now();
		const bool amd = target.device != nullptr;
		if (!amd) {
			cl_platform_id* platforms;
			cl_device_id* devices;
			cl_int index = 0;
			SetupPlatform(&platforms, &index);
			std::unique_ptr<cl_platform_id, decltype(&std::free)> platform_ids(platforms, std::free);
			SetupDevice(platforms, &devices, index);
			std::unique_ptr<cl_device_id, decltype(&std::free)> device_ids(devices, std::free);
			target = {platforms[index], devices[0]};
		}
		plan = opencl_host::check_limits(target.device, lanes, payload, relations);
		if (amd) {
			reservation = std::make_unique<amd_opencl::Reservation>();
			const auto available = amd_opencl::available_memory();
			std::cout << "\nAMD buffer estimates in bytes: grid=" << plan.grid_device
					  << " search=" << plan.search_device << " host=" << plan.host_peak + cpu_grid
					  << " available=" << available << std::endl;
			amd_opencl::require_memory(available, plan.host_peak + cpu_grid);
		}
		context = session.get(target);
		SetupQueue(&queue, context, &target.device, profile.enabled());
		profile.host("context_queue", start);
		start = profile.now();
		const bool cached = setup_kernel_programs(programs, context, &target.device, binary_dir, amd);
		profile.host("program_cache", start);
		profile.device_info(target.device, cached);
		if (!amd) checkErr(clUnloadPlatformCompiler(target.platform));
		const char names[][50] = { "kernel1", "kernel2" };
		SetupKernel(kernels, programs, 2, names);
		cl_uint dimensions = 0;
		checkErr(clGetDeviceInfo(target.device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, sizeof(dimensions), &dimensions, nullptr));
		if (dimensions < 3) throw std::runtime_error("The grid requires three work-item dimensions");
		std::vector<size_t> limits(dimensions);
		checkErr(clGetDeviceInfo(target.device, CL_DEVICE_MAX_WORK_ITEM_SIZES,
								 limits.size() * sizeof(size_t), limits.data(), nullptr));
		std::copy_n(limits.begin(), 3, wi_sizes);
		size_t device_group = 0, kernel_group = 0;
		checkErr(clGetDeviceInfo(target.device, CL_DEVICE_MAX_WORK_GROUP_SIZE,
								 sizeof(device_group), &device_group, nullptr), "CL_DEVICE_MAX_WORK_GROUP_SIZE");
		checkErr(clGetKernelWorkGroupInfo(kernels[0], target.device, CL_KERNEL_WORK_GROUP_SIZE,
										  sizeof(kernel_group), &kernel_group, nullptr), "CL_KERNEL_WORK_GROUP_SIZE");
		opencl_host::GridLaunch::check_limits(device_group, kernel_group, wi_sizes);
		// Compilation can change the balance on a shared-memory GPU.
		if (amd) amd_opencl::require_memory(amd_opencl::available_memory(), plan.host_peak + cpu_grid);
	}

	~EngineKernels() {
		for (auto kernel : kernels) if (kernel) clReleaseKernel(kernel);
		for (auto program : programs) if (program) clReleaseProgram(program);
		if (queue) clReleaseCommandQueue(queue);
	}
};

void check_amd_opencl(OpenCLTarget target) {
	opencl_host::Session session;
	EngineKernels engine;
	opencl_host::Profile profile(false);
	engine.initialize(session, target, "", 0, profile);
	printf("\nAMD OpenCL kernels built successfully. No search was run.\n");
}

void main_procedure_cl(cache& c, const std::vector<model>& ms, const szv_grid& ig,
    const precalculate& p, const parallel_mc& par, const vec& corner1, const vec& corner2, const int seed,
    std::vector<output_container>& outs, const std::string& opencl_binary_path,
	const std::vector<std::vector<std::string>>& ligand_names, OpenCLTarget target,
	opencl_host::Profile& profile, opencl_host::Session& session) {

/**************************************************************************/
/***************************    OpenCL Init    ****************************/
/**************************************************************************/

	const bool amd = target.device != nullptr;
	EngineKernels engine;
	printf("\nUsing random seed: %d", seed);
	const opencl_host::GridLaunch launch({c.gd[0].n, c.gd[1].n, c.gd[2].n});
	const compute::Relations relations(ig.m_data.m_data, {ig.m_data.dim0(), ig.m_data.dim1(), ig.m_data.dim2()},
									   ms.front().grid_atoms.size(), compute::GridLayout::max_relations);
	const size_t cpu_grid = GRIDS_SIZE * sizeof(fl) * launch.points[0] * launch.points[1] * launch.points[2];
	engine.initialize(session, target, opencl_binary_path, par.mc.thread, profile, cpu_grid, launch.bytes(), relations.bytes());
	auto start = profile.now();
	opencl_host::TransferEvents grid_events(profile);
	auto context = engine.context;
	auto queue = engine.queue;
	auto& kernels = engine.kernels;
	auto& max_wi_size = engine.wi_sizes;

	/**************************************************************************/
	/************************    Original Vina code    ************************/
	/**************************************************************************/
	sz nat = num_atom_types(c.atu);
	if (c.grids.size() != GRIDS_SIZE || nat > GRIDS_SIZE)
		throw std::runtime_error("Unexpected OpenCL grid count");

	szv needed;
	for (int i = 0; i < nat; i++) {
		if (!c.grids[i].initialized()) {
			needed.push_back(i);
			c.grids[i].init(c.gd);
		}
	}

	if (needed.size() != GRIDS_SIZE) throw std::runtime_error("Expected a complete set of fresh OpenCL grids");
	flv affinities(needed.size());

	grid& g = c.grids[needed.front()];              

	const fl cutoff_sqr = p.cutoff_sqr();         

	for (int i = 0; i < 3; i++) {
		if (ig.m_init[i] != g.m_init[i]) {
			throw std::runtime_error("m_init not equal!");
		}
		if (ig.m_range[i] != g.m_range[i]) {
			throw std::runtime_error("m_range not equal!");
		}
	}

	vec authentic_v(1000, 1000, 1000); // FIXME? this is here to avoid max_fl/max_fl

	/**************************************************************************/
	/************************    Kernel1    ***********************/
	/**************************************************************************/
	rng generator(static_cast<rng::result_type>(seed));
	const model& m = ms.front();

	if (amd) amd_opencl::require_memory(amd_opencl::available_memory(), engine.plan.host_peak);
	// Preparing protein atoms related data
	// Drain all nonblocking transfers before the borrowed headers and shared settings go away.
	grids_cl headers{};
	opencl_host::Buffers shared(queue), grid_buffers(queue);
	pa_cl* pa_ptr = (pa_cl*)grid_buffers.allocate(sizeof(pa_cl));
	if(MAX_NUM_OF_PROTEIN_ATOMS <= m.grid_atoms.size()){throw std::runtime_error("pocket too large!");}
	for (int i = 0; i < m.grid_atoms.size(); i++) {
		pa_ptr->atoms[i].types[0] = m.grid_atoms[i].el;
		pa_ptr->atoms[i].types[1] = m.grid_atoms[i].ad;
		pa_ptr->atoms[i].types[2] = m.grid_atoms[i].xs;
		pa_ptr->atoms[i].types[3] = m.grid_atoms[i].sy;
		for (int j = 0; j < 3; j++)pa_ptr->atoms[i].coords[j] = m.grid_atoms[i].coords.data[j];
	}
	size_t pa_size = sizeof(pa_cl);

	// Preaparing precalculated look up table related data
	pre_cl* pre_ptr = (pre_cl*)grid_buffers.allocate(sizeof(pre_cl));
	pre_ptr->m_cutoff_sqr = p.cutoff_sqr();
	pre_ptr->factor = p.factor;
	pre_ptr->n = p.n;
	if(MAX_P_DATA_M_DATA_SIZE <= p.data.m_data.size()){throw std::runtime_error("LUT too large!");}
	for (int i = 0; i < p.data.m_data.size(); i++) {
		pre_ptr->m_data[i].factor = p.data.m_data[i].factor;
		if(FAST_SIZE != p.data.m_data[i].fast.size()){throw std::runtime_error("fast too large!");}
		if(SMOOTH_SIZE != p.data.m_data[i].smooth.size()){throw std::runtime_error("smooth too large!");}

		for (int j = 0; j < FAST_SIZE; j++) {
			pre_ptr->m_data[i].fast[j] = p.data.m_data[i].fast[j];
		}
		for (int j = 0; j < SMOOTH_SIZE; j++) {
			pre_ptr->m_data[i].smooth[j][0] = p.data.m_data[i].smooth[j].first;
			pre_ptr->m_data[i].smooth[j][1] = p.data.m_data[i].smooth[j].second;
		}
	}
	size_t pre_size = sizeof(pre_cl);

	// Preparing grid boundries
	gb_cl* gb_ptr = (gb_cl*)grid_buffers.allocate(sizeof(gb_cl));
	gb_ptr->dims[0] = ig.m_data.dim0(); gb_ptr->dims[1] = ig.m_data.dim1(); gb_ptr->dims[2] = ig.m_data.dim2();
	for (int i = 0; i < 3; i++)gb_ptr->init[i] = ig.m_init.data[i];
	for (int i = 0; i < 3; i++)gb_ptr->range[i] = ig.m_range.data[i];
	size_t gb_size = sizeof(gb_cl);

	const auto ar_size = relations.bytes();
	auto* ar_ptr = static_cast<std::int32_t*>(grid_buffers.allocate(ar_size));
	relations.pack(ar_ptr);

	headers.atu = c.atu;
	headers.slope = c.slope;
	int grids_front = -1;
	for (int i = 0; i < GRIDS_SIZE; ++i) {
		const auto& src = c.grids[i];
		if (!src.initialized()) throw std::runtime_error("Uninitialized OpenCL grid");
		launch.check_shape({src.m_data.dim0(), src.m_data.dim1(), src.m_data.dim2()});
		if (grids_front < 0) grids_front = i;
		auto& dst = headers.grids[i];
		dst.offset = static_cast<unsigned int>(i * launch.stride());
		dst.m_i = src.m_data.dim0();
		dst.m_j = src.m_data.dim1();
		dst.m_k = src.m_data.dim2();
		for (int j = 0; j < 3; ++j) {
			dst.m_init[j] = src.m_init[j];
			dst.m_factor[j] = src.m_factor[j];
			dst.m_dim_fl_minus_1[j] = src.m_dim_fl_minus_1[j];
			dst.m_factor_inv[j] = src.m_factor_inv[j];
		}
	}
	if (grids_front < 0) throw std::runtime_error("No initialized OpenCL grid");

	// miscellaneous
	mis_cl* mis_ptr = (mis_cl*)shared.allocate(sizeof(mis_cl));
	mis_ptr->needed_size = needed.size();
	mis_ptr->epsilon_fl = epsilon_fl;
	mis_ptr->cutoff_sqr = cutoff_sqr;
	mis_ptr->max_fl = max_fl;
	//mis_ptr->torsion_size = tmp.c.ligands[0].torsions.size();
	//mis_ptr->max_bfgs_steps = quasi_newton_par_max_steps;
	//mis_ptr->search_depth = par.mc.search_depth;
	mis_ptr->mutation_amplitude = par.mc.mutation_amplitude;
	mis_ptr->total_wi = amd ? par.mc.thread : max_wi_size[0] * max_wi_size[1];
	mis_ptr->thread = par.mc.thread;
	mis_ptr->ar_mi = ig.m_data.m_i;
	mis_ptr->ar_mj = ig.m_data.m_j;
	mis_ptr->ar_mk = ig.m_data.m_k;
	mis_ptr->grids_front = grids_front;
	for (int i = 0; i < 3; i++) mis_ptr->authentic_v[i] = authentic_v[i];
	for (int i = 0; i < 3; i++) mis_ptr->hunt_cap[i] = par.mc.hunt_cap[i];
	size_t mis_size = sizeof(mis_cl);

	float* needed_ptr = (float*)grid_buffers.allocate(mis_ptr->needed_size * sizeof(float));
	for (int i = 0; i < mis_ptr->needed_size; i++)needed_ptr[i] = needed[i];

	cl_mem pre_gpu = shared.buffer(context, CL_MEM_READ_ONLY, pre_size);
	grid_buffers.write(pre_gpu, pre_size, pre_ptr, grid_events.next("upload_lookup"));

	cl_mem pa_gpu = grid_buffers.buffer(context, CL_MEM_READ_ONLY, pa_size);
	grid_buffers.write(pa_gpu, pa_size, pa_ptr, grid_events.next("upload_receptor"));

	cl_mem gb_gpu = grid_buffers.buffer(context, CL_MEM_READ_ONLY, gb_size);
	grid_buffers.write(gb_gpu, gb_size, gb_ptr, grid_events.next("upload_bounds"));

	cl_mem ar_gpu = grid_buffers.buffer(context, CL_MEM_READ_ONLY, ar_size);
	grid_buffers.write(ar_gpu, ar_size, ar_ptr, grid_events.next("upload_relations"));

	cl_mem grids_gpu = shared.buffer(context, CL_MEM_READ_ONLY, sizeof(headers));
	cl_mem payload_gpu = shared.buffer(context, CL_MEM_READ_WRITE, launch.bytes());
	grid_buffers.clear_grid(payload_gpu, launch.bytes(), grid_events.next("fill_grids"));
	grid_buffers.write(grids_gpu, sizeof(headers), &headers, grid_events.next("upload_grids"));

	cl_mem needed_gpu = grid_buffers.buffer(context, CL_MEM_READ_WRITE, mis_ptr->needed_size * sizeof(float));
	grid_buffers.write(needed_gpu, mis_ptr->needed_size * sizeof(float), needed_ptr, grid_events.next("upload_types"));

	cl_mem mis_gpu = shared.buffer(context, CL_MEM_READ_ONLY, mis_size);
	grid_buffers.write(mis_gpu, mis_size, mis_ptr, grid_events.next("upload_settings"));

	grid_buffers.finish();
	profile.host("grid_prepare_upload_wait", start);
	grid_events.report();

	SetKernelArg(kernels[0], 0, sizeof(cl_mem), &pre_gpu);
	SetKernelArg(kernels[0], 1, sizeof(cl_mem), &pa_gpu);
	SetKernelArg(kernels[0], 2, sizeof(cl_mem), &gb_gpu);
	SetKernelArg(kernels[0], 3, sizeof(cl_mem), &ar_gpu);
	SetKernelArg(kernels[0], 4, sizeof(cl_mem), &grids_gpu);
	SetKernelArg(kernels[0], 5, sizeof(cl_mem), &mis_gpu);
	SetKernelArg(kernels[0], 6, sizeof(cl_mem), &needed_gpu);
	SetKernelArg(kernels[0], 7, sizeof(int), &c.atu);
	SetKernelArg(kernels[0], 8, sizeof(int), &nat);
	SetKernelArg(kernels[0], 9, sizeof(cl_mem), &payload_gpu);

	if (amd) amd_opencl::check_reserve();
#ifdef NDEBUG
#ifdef _WIN32
	const bool terminal = _isatty(_fileno(stdout)) != 0;
#else
	const bool terminal = isatty(fileno(stdout)) != 0;
#endif
	opencl_host::Progress progress(par.display_progress, terminal);
#endif

	start = profile.now();
	opencl_host::Event kernel1;
	checkErr(clEnqueueNDRangeKernel(queue, kernels[0], 3, nullptr, launch.global.data(), launch.local.data(),
									 0, nullptr, kernel1.out()), "clEnqueueNDRangeKernel");
	const auto grid_status = clWaitForEvents(1, kernel1.out());
	profile.host("grid_wait", start);
	profile.device("grid", kernel1.get());
	checkErr(grid_status, "clWaitForEvents");
	kernel1.close();
	grid_buffers.close();
/**************************************************************************/
/************************    Kernel2    ***********************/
/**************************************************************************/
	int num_ligands = ms.size();

	bool any_results = false;
	for (int ligand_count = 0; ligand_count < num_ligands; ligand_count++) {
# ifndef NDEBUG
		printf("\nDocking ligand: %s", ligand_names[ligand_count][0].c_str());
# endif
	const bool accepted = opencl_host::process_input(ligand_count, ligand_names.at(ligand_count).at(0), amd, std::cerr, [&] {
		if (amd) amd_opencl::require_memory(amd_opencl::available_memory(), engine.plan.per_ligand);
		opencl_host::Buffers item(queue);
		opencl_host::TransferEvents transfers(profile, ligand_count);
		start = profile.now();
		const model& m = ms[ligand_count];
		if (m.ligands.size() != 1) throw opencl_host::UnsupportedInput("Expected exactly one ligand");
		if (m.atoms.size() >= MAX_NUM_OF_ATOMS) throw opencl_host::UnsupportedInput("Too many atoms");
		output_type tmp(m.get_size(), 0);
		const auto torsions = tmp.c.ligands[0].torsions.size();
		const int last_mutation = opencl_host::last_mutation_index(torsions);
		const int torsion_size = static_cast<int>(torsions);
		// Generate random maps
		random_maps* rand_maps_ptr = (random_maps*)item.allocate(sizeof(random_maps));
		for (int i = 0; i < MAX_NUM_OF_RANDOM_MAP; i++) {
			rand_maps_ptr->int_map[i] = random_int(0, last_mutation, generator);
			rand_maps_ptr->pi_map[i] = random_fl(-pi, pi, generator);
		}
		for (int i = 0; i < MAX_NUM_OF_RANDOM_MAP; i++) {
			vec rand_coords = random_inside_sphere(generator);
			for (int j = 0; j < 3; j++) {
				rand_maps_ptr->sphere_map[i][j] = rand_coords[j];
			}
		}
		size_t rand_maps_size = sizeof(*rand_maps_ptr);

		// Preparing random initial conformations
		output_type_cl* ric_ptr = (output_type_cl*)item.allocate(par.mc.thread * sizeof(output_type_cl));
		for (int i = 0; i < par.mc.thread; i++) {
			tmp.c.randomize(corner1, corner2, generator);
			for (int j = 0; j < 3; j++)ric_ptr[i].position[j] = tmp.c.ligands[0].rigid.position[j];
			ric_ptr[i].orientation[0] = tmp.c.ligands[0].rigid.orientation.R_component_1();
			ric_ptr[i].orientation[1] = tmp.c.ligands[0].rigid.orientation.R_component_2();
			ric_ptr[i].orientation[2] = tmp.c.ligands[0].rigid.orientation.R_component_3();
			ric_ptr[i].orientation[3] = tmp.c.ligands[0].rigid.orientation.R_component_4();
			for (int j = 0; j < tmp.c.ligands[0].torsions.size(); j++)ric_ptr[i].lig_torsion[j] = tmp.c.ligands[0].torsions[j];
		}
		size_t ric_size = par.mc.thread * sizeof(output_type_cl);

		// Preparing m related data
		m_cl* m_ptr = (m_cl*)item.allocate(sizeof(m_cl));
		for (int i = 0; i < m.atoms.size(); i++) {
			m_ptr->atoms[i].types[0] = m.atoms[i].el;// To store 4 atoms types (el, ad, xs, sy)
			m_ptr->atoms[i].types[1] = m.atoms[i].ad;
			m_ptr->atoms[i].types[2] = m.atoms[i].xs;
			m_ptr->atoms[i].types[3] = m.atoms[i].sy;
			for (int j = 0; j < 3; j++) {
				m_ptr->atoms[i].coords[j] = m.atoms[i].coords[j];// To store atom coords
			}
		}

		// To store atoms coords
		for (int i = 0; i < m.coords.size(); i++) {
			for (int j = 0; j < 3; j++) {
				m_ptr->m_coords.coords[i][j] = m.coords[i].data[j];
			}
		}

		//To store minus forces
		for (int i = 0; i < m.coords.size(); i++) {
			for (int j = 0; j < 3; j++) {
				m_ptr->minus_forces.coords[i][j] = m.minus_forces[i].data[j];
			}
		}

		// Preparing ligand data
		if (m.num_other_pairs() != 0) throw opencl_host::UnsupportedInput("Unsupported inter-ligand pairs"); // Only one ligand supported!
		m_ptr->ligand.pairs.num_pairs = m.ligands[0].pairs.size();
		if (m.ligands[0].pairs.size() >= MAX_NUM_OF_LIG_PAIRS) { throw opencl_host::UnsupportedInput("Too many ligand pairs"); }
		for (int i = 0; i < m_ptr->ligand.pairs.num_pairs; i++) {
			m_ptr->ligand.pairs.type_pair_index[i] = m.ligands[0].pairs[i].type_pair_index;
			m_ptr->ligand.pairs.a[i] = m.ligands[0].pairs[i].a;
			m_ptr->ligand.pairs.b[i] = m.ligands[0].pairs[i].b;
		}
		m_ptr->ligand.begin = m.ligands[0].begin; // 0
		m_ptr->ligand.end = m.ligands[0].end; // 29
		const ligand& m_ligand = m.ligands[0];
		if(m_ligand.end >= MAX_NUM_OF_ATOMS){throw opencl_host::UnsupportedInput("Atom range exceeds the device limit");}

		// Store root node
		m_ptr->ligand.rigid.atom_range[0][0] = m_ligand.node.begin;
		m_ptr->ligand.rigid.atom_range[0][1] = m_ligand.node.end;
		for (int i = 0; i < 3; i++) m_ptr->ligand.rigid.origin[0][i] = m_ligand.node.get_origin()[i];
		for (int i = 0; i < 9; i++) m_ptr->ligand.rigid.orientation_m[0][i] = m_ligand.node.get_orientation_m().data[i];
		m_ptr->ligand.rigid.orientation_q[0][0] = m_ligand.node.orientation().R_component_1();
		m_ptr->ligand.rigid.orientation_q[0][1] = m_ligand.node.orientation().R_component_2();
		m_ptr->ligand.rigid.orientation_q[0][2] = m_ligand.node.orientation().R_component_3();
		m_ptr->ligand.rigid.orientation_q[0][3] = m_ligand.node.orientation().R_component_4();
		for (int i = 0; i < 3; i++) { m_ptr->ligand.rigid.axis[0][i] = 0; m_ptr->ligand.rigid.relative_axis[0][i] = 0; m_ptr->ligand.rigid.relative_origin[0][i] = 0; }
		
		
		// Store children nodes (in depth-first order)
		struct tmp_struct {
			int start_index = 0;
			int parent_index = 0;
			void store_node(const tree<segment>& child_ptr, rigid_cl& rigid) {
				if (start_index + 1 >= MAX_NUM_OF_RIGID) throw opencl_host::UnsupportedInput("Too many rigid nodes");
				++start_index; // index 0 is the root
				rigid.parent[start_index] = parent_index;
				rigid.atom_range[start_index][0] = child_ptr.node.begin;
				rigid.atom_range[start_index][1] = child_ptr.node.end;
				for (int i = 0; i < 9; i++) rigid.orientation_m[start_index][i] = child_ptr.node.get_orientation_m().data[i];
				rigid.orientation_q[start_index][0] = child_ptr.node.orientation().R_component_1();
				rigid.orientation_q[start_index][1] = child_ptr.node.orientation().R_component_2();
				rigid.orientation_q[start_index][2] = child_ptr.node.orientation().R_component_3();
				rigid.orientation_q[start_index][3] = child_ptr.node.orientation().R_component_4();
				for (int i = 0; i < 3; i++) {
					rigid.origin[start_index][i] = child_ptr.node.get_origin()[i];
					rigid.axis[start_index][i] = child_ptr.node.get_axis()[i];
					rigid.relative_axis[start_index][i] = child_ptr.node.relative_axis[i];
					rigid.relative_origin[start_index][i] = child_ptr.node.relative_origin[i];
				}

				if (child_ptr.children.size() == 0) return;
				else {	
					int parent_index_tmp = start_index;
					for (int i = 0; i < child_ptr.children.size(); i++) {
						this->parent_index = parent_index_tmp; // Update parent index
						this->store_node(child_ptr.children[i], rigid);
					}
				}
			}
		};
		tmp_struct ts;
 		for (int i = 0; i < m_ligand.children.size(); i++) {
			ts.parent_index = 0; // Start a new branch, whose parent is 0
			ts.store_node(m_ligand.children[i], m_ptr->ligand.rigid);
		}
		m_ptr->ligand.rigid.num_children = ts.start_index;
		// set children_map
		for (int i = 0; i < MAX_NUM_OF_RIGID; i++)
			for (int j = 0; j < MAX_NUM_OF_RIGID; j++)
				m_ptr->ligand.rigid.children_map[i][j] = false;
		for (int i = 1; i < m_ptr->ligand.rigid.num_children + 1; i++) {
			int parent_index = m_ptr->ligand.rigid.parent[i];
			m_ptr->ligand.rigid.children_map[parent_index][i] = true;
		}
		if (m.num_movable_atoms() > m.atoms.size())
			throw std::invalid_argument("Movable atom count exceeds atom count");
		m_ptr->m_num_movable_atoms = static_cast<int>(m.num_movable_atoms());
		size_t m_size = sizeof(m_cl);

		const size_t coords_size = par.mc.thread * sizeof(ligand_atom_coords_cl);
		auto* result_coords_ptr = static_cast<ligand_atom_coords_cl*>(item.allocate(coords_size));
		auto* result_ptr = static_cast<output_type_cl*>(item.allocate(ric_size));

		profile.host("ligand_preparation", start, ligand_count);
		start = profile.now();
		cl_mem ric_gpu = item.buffer(context, CL_MEM_READ_ONLY, ric_size);
		item.write(ric_gpu, ric_size, ric_ptr, transfers.next("upload_initial"));
		cl_mem m_gpu = item.buffer(context, CL_MEM_READ_WRITE, m_size);
		item.write(m_gpu, m_size, m_ptr, transfers.next("upload_model"));
		cl_mem random_maps_gpu = item.buffer(context, CL_MEM_READ_ONLY, rand_maps_size);
		item.write(random_maps_gpu, rand_maps_size, rand_maps_ptr, transfers.next("upload_random"));
		cl_mem result_coords_gpu = item.output_buffer(context, coords_size, transfers.next("fill_coordinates"));
		cl_mem result_gpu = item.output_buffer(context, ric_size, transfers.next("fill_results"));
		item.finish();
		profile.host("upload_wait", start, ligand_count);
		transfers.report();

		SetKernelArg(kernels[1], 0, sizeof(cl_mem), &ric_gpu);
		SetKernelArg(kernels[1], 1, sizeof(cl_mem), &m_gpu);
		SetKernelArg(kernels[1], 2, sizeof(cl_mem), &pre_gpu);
		SetKernelArg(kernels[1], 3, sizeof(cl_mem), &grids_gpu);
		SetKernelArg(kernels[1], 4, sizeof(cl_mem), &random_maps_gpu);
		SetKernelArg(kernels[1], 5, sizeof(cl_mem), &result_coords_gpu);
		SetKernelArg(kernels[1], 6, sizeof(cl_mem), &result_gpu);
		SetKernelArg(kernels[1], 7, sizeof(cl_mem), &mis_gpu);
		SetKernelArg(kernels[1], 8, sizeof(int),	&torsion_size);
		SetKernelArg(kernels[1], 9, sizeof(int),	&par.mc.search_depth[ligand_count]);
		SetKernelArg(kernels[1], 10, sizeof(int),	&par.mc.ssd_par.bfgs_steps[ligand_count]);
		SetKernelArg(kernels[1], 11, sizeof(cl_mem), &payload_gpu);

		start = profile.now();
		opencl_host::Event event;
		if (amd) {
			std::function<void(cl_event, size_t, size_t)> observe;
			if (profile.enabled()) {
				observe = [&](cl_event command, size_t offset, size_t count) {
					profile.device("search", command, ligand_count, offset, count);
				};
			}
			checkErr(amd_opencl::dispatch(queue, kernels[1], par.mc.thread, event.out(),
										 amd_opencl::check_reserve, observe));
			profile.host("search_wait", start, ligand_count);
		} else {
			size_t kernel2_global_size[2] = { 512, 32 };
			size_t kernel2_local_size[2] = { 16, 2 };
			checkErr(clEnqueueNDRangeKernel(queue, kernels[1], 2, nullptr, kernel2_global_size,
										   kernel2_local_size, 0, nullptr, event.out()), "clEnqueueNDRangeKernel");
			const auto status = clWaitForEvents(1, event.out());
			profile.host("search_wait", start, ligand_count);
			profile.device("search", event.get(), ligand_count, 0, par.mc.thread);
			checkErr(status, "clWaitForEvents");
		}

		event.close();
		start = profile.now();
		item.read(result_gpu, ric_size, result_ptr, transfers.next("download_results"));
		item.read(result_coords_gpu, coords_size, result_coords_ptr, transfers.next("download_coordinates"));
		item.finish();
		profile.host("download_wait", start, ligand_count);
		transfers.report();
		start = profile.now();

		if (amd) amd_opencl::check_reserve();
		for (int lane = 0; lane < par.mc.thread; ++lane)
			opencl_host::validate_output(result_ptr[lane], result_coords_ptr[lane], torsion_size, lane);
		auto result_vina = opencl_host::cl_to_vina(*m_ptr, result_ptr, result_coords_ptr,
			par.mc.thread, torsion_size);
		// if empty, something goes wrong in the device part
		if (result_vina.size() == 0) {
			throw opencl_host::Error("OpenCL returned no results");
		}

		// Write back to vina
		for (int i = 0; i < par.mc.thread; i++) {
			add_to_output_container(outs[ligand_count], result_vina[i], par.mc.min_rmsd, par.mc.num_saved_mins);
		}
		if (outs[ligand_count].empty()) throw opencl_host::Error("No results after OpenCL conversion");
		profile.host("result_conversion", start, ligand_count);
		item.close();
	});
	if (accepted) any_results = true;
	else outs[ligand_count].clear();
	}
	if (!any_results) throw std::runtime_error("No supported ligands in the parsed batch");

	shared.close();
#ifdef NDEBUG
	progress.finish();
#endif
}
