#pragma once
struct OpenCLTarget;

struct szv_grid;
namespace opencl_host { class Profile; class Session; }

void check_amd_opencl(OpenCLTarget target);

void main_procedure_cl(cache& c, const std::vector<model>& ms, const szv_grid& ig,
    const precalculate& p, const parallel_mc& par, const vec& corner1, const vec& corner2, const int seed,
    std::vector<output_container>& outs, const std::string& opencl_binary_path,
    const std::vector<std::vector<std::string>>& ligand_names, OpenCLTarget target,
    opencl_host::Profile& profile, opencl_host::Session& session);
