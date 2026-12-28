#pragma once

#include <stdexcept>
#include <vector>
#include "conf.h"
#include "kernel2.h"

namespace opencl_host {

// Convert validated lanes in device order. The kernel packs movable non-hydrogen
// atoms first and zero-fills the tail. A real atom can also be at the origin.
inline std::vector<output_type> cl_to_vina(const m_cl& model, const output_type_cl* results,
                                           const ligand_atom_coords_cl* packed, int lanes, int torsions) {
    if (model.m_num_movable_atoms < 0 || model.m_num_movable_atoms > MAX_NUM_OF_ATOMS ||
        lanes < 0 || torsions < 0 || torsions > MAX_NUM_OF_LIG_TORSION)
        throw std::invalid_argument("Invalid OpenCL result dimensions");

    int heavy = 0;
    for (int i = 0; i < model.m_num_movable_atoms; ++i)
        if (model.atoms[i].types[0] != EL_TYPE_H) ++heavy;

    std::vector<output_type> poses;
    poses.reserve(lanes);
    for (int lane = 0; lane < lanes; ++lane) {
        const auto& result = results[lane];
        poses.emplace_back(conf{}, result.e);
        auto& pose = poses.back();
        pose.c.ligands.resize(1);
        auto& ligand = pose.c.ligands.front();
        for (int j = 0; j < 3; ++j) ligand.rigid.position[j] = result.position[j];
        ligand.rigid.orientation = qt(result.orientation[0], result.orientation[1],
                                      result.orientation[2], result.orientation[3]);
        ligand.torsions.assign(result.lig_torsion, result.lig_torsion + torsions);
        pose.coords.reserve(heavy);
        for (int i = 0; i < heavy; ++i) {
            const auto& xyz = packed[lane].coords[i];
            pose.coords.emplace_back(xyz[0], xyz[1], xyz[2]);
        }
    }
    return poses;
}

}  // namespace opencl_host
