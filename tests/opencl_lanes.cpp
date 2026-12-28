// Exercise the production kernel's indexing and per-lane state without an OpenCL driver.
// Use increasing lane IDs as scores so reuse of a previous lane's best value is visible.
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../pocketvina/lib/opencl_results.h"

namespace {
size_t width, height, id;
std::vector<unsigned> visits;
const m_cl* input_model;
size_t get_global_linear_id() { return id; }
size_t get_global_size(int axis) { return axis == 0 ? width : height; }

void mutate_conf_cl(int, output_type_cl* value, ...) {
    const auto lane = static_cast<size_t>(value->position[0]);
    ++visits.at(lane);
}
void set(...) {}
void rilc_bfgs(output_type_cl* value, change_cl*, m_cl* lane, const lig_pairs_cl* pairs,
               const pre_cl*, const grids_cl*, const float*, const mis_cl*, int, int) {
    // Each lane shares the input pair table, but its working coordinates are private.
    assert(pairs == &input_model->ligand.pairs);
    assert(lane != input_model && lane->m_num_movable_atoms == 2);
    assert(lane->atoms[1].types[0] == EL_TYPE_H && lane->ligand.rigid.num_children == 1);
    assert(input_model->m_coords.coords[1][0] == 5);
    lane->m_coords.coords[1][0] = 9;
    value->e = value->position[0];
}

#define __kernel
#define __global
#define __private
#include "../pocketvina/OpenCL/src/kernels/kernel2.cl"
#undef __private
#undef __global
#undef __kernel

void check_coordinates() {
    m_cl model{};
    model.m_num_movable_atoms = 5;
    // The movable prefix includes two hydrogens. The last heavy atom is fixed.
    for (int i = 0; i < 6; ++i) {
        model.atoms[i].types[0] = (i == 1 || i == 3) ? EL_TYPE_H : 1;
        model.atoms[i].types[1] = 1;
    }
    output_type_cl results[4]{};
    ligand_atom_coords_cl packed[4]{};
    for (int lane = 0; lane < 4; ++lane) {
        auto& result = results[lane];
        result.e = -1 - lane;
        result.position[0] = lane + 0.25f;
        result.orientation[0] = 1;
        result.lig_torsion[0] = lane + 0.5f;
        for (int i = 0; i < 6; ++i)
            for (int axis = 0; axis < 3; ++axis)
                model.m_coords.coords[i][axis] = i == lane * 2 ? 0 : 100 * lane + 10 * i + axis + 1;
        get_heavy_atom_movable_coords(&result, &model, &packed[lane]);
        for (int i = 3; i < MAX_NUM_OF_ATOMS; ++i) {
            for (float& value : packed[lane].coords[i]) {
                assert(value == 0);
                value = 99;  // Confirm that the host ignores everything beyond the packed prefix.
            }
        }
    }
    auto poses = opencl_host::cl_to_vina(model, results, packed, 4, 1);
    assert(poses.size() == 4);
    for (int lane = 0; lane < 4; ++lane) {
        const auto& pose = poses[lane];
        assert(pose.e == results[lane].e && pose.coords.size() == 3);
        const auto& ligand = pose.c.ligands.at(0);
        assert(ligand.rigid.position[0] == results[lane].position[0]);
        assert(ligand.rigid.orientation.R_component_1() == 1);
        assert(ligand.torsions.size() == 1 && ligand.torsions[0] == results[lane].lig_torsion[0]);
        for (int i = 0; i < 3; ++i)
            for (int axis = 0; axis < 3; ++axis)
                assert(pose.coords[i][axis] == (i == lane ? 0 : 100 * lane + 20 * i + axis + 1));
    }

    model.m_num_movable_atoms = MAX_NUM_OF_ATOMS;
    for (auto& atom : model.atoms) atom.types[0] = EL_TYPE_H;
    assert(opencl_host::cl_to_vina(model, results, packed, 1, 0)[0].coords.empty());
    for (auto& atom : model.atoms) atom.types[0] = 1;
    packed[0] = {};
    assert(opencl_host::cl_to_vina(model, results, packed, 1, 0)[0].coords.size() == MAX_NUM_OF_ATOMS);
    for (int invalid : {-1, MAX_NUM_OF_ATOMS + 1}) {
        model.m_num_movable_atoms = invalid;
        try {
            opencl_host::cl_to_vina(model, results, packed, 1, 0);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
}

void check(int n, int legacy_stride, size_t x, size_t y) {
    width = x;
    height = y;
    visits.assign(n, 0);
    mis_cl settings{};
    settings.thread = n;
    settings.total_wi = legacy_stride;
    m_cl model{};
    input_model = &model;
    model.m_num_movable_atoms = 2;
    model.atoms[0].types[0] = 1;
    model.atoms[1].types[0] = EL_TYPE_H;
    model.m_coords.coords[1][0] = 5;
    model.ligand.rigid.num_children = 1;
    model.ligand.pairs.num_pairs = 1;
    model.ligand.pairs.b[0] = 1;
    random_maps maps{};
    std::vector<output_type_cl> inputs(n), results(n + 1);
    std::vector<ligand_atom_coords_cl> coords(n + 1);
    for (int i = 0; i < n; ++i) {
        inputs[i].position[0] = static_cast<float>(i);
        inputs[i].e = -1;
        results[i].e = -1;
        coords[i].coords[0][0] = -1;
    }
    results[n].e = coords[n].coords[0][0] = -2;
    for (id = 0; id < width * height; ++id)
        kernel2(inputs.data(), &model, nullptr, nullptr, &maps, coords.data(), results.data(), &settings, 0, 1, 0, nullptr);
    for (int i = 0; i < n; ++i) {
        if (visits[i] != 1 || results[i].e != i || coords[i].coords[0][0] != 0) {
            std::fprintf(stderr, "lane %d of %d: %u visits, score %g, coordinate %g\n",
                         i, n, visits[i], results[i].e, coords[i].coords[0][0]);
            std::exit(EXIT_FAILURE);
        }
    }
    assert(results[n].e == -2 && coords[n].coords[0][0] == -2);
}
}  // namespace

int main() {
    check_coordinates();
    for (int n : {1, 8000, 16383, 16384, 16385, 32768, 32769, 49155})
        check(n, 1024 * 1024, 512, 32);
    // A smaller device-limit product used to cause duplicate visits. With
    // equal sizes the visits were unique but the previous best leaked.
    check(129, 32, 16, 4);
    check(130, 64, 16, 4);
}
