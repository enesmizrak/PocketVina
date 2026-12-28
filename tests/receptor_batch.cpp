// Compare batch preparation with the previous independent per-input path, without an OpenCL driver.
#include <cassert>
#include <cmath>
#include <fstream>
#include <sstream>
#include "parse_batch.h"
#include "everything.h"
#include "weighted_terms.h"
#include "non_cache.h"
#include "file.h"

// Count calls to both overloads while exercising the production parser.
#define parse_receptor_pdbqt read_receptor
#include "../pocketvina/lib/parse_pdbqt.cpp"
#undef parse_receptor_pdbqt

static int reads = 0;
model parse_receptor_pdbqt(const path& name) {
    ++reads;
    return read_receptor(name);
}
model parse_receptor_pdbqt(const path& name, const path& flex) {
    ++reads;
    return read_receptor(name, flex);
}

static void compare(model& actual, model& expected, const non_cache& shared, const grid_dims& gd,
                    const precalculate& prec) {
    non_cache independent(expected, gd, &prec, 1e6);
    assert(shared.index().m_data.m_data == independent.index().m_data.m_data);
    const vec cap(1000, 1000, 1000);
    const auto initial = expected.get_initial_conf();
    change a(actual.get_size()), b(expected.get_size());
    const fl ea = actual.eval_deriv(prec, shared, cap, initial, a);
    const fl eb = expected.eval_deriv(prec, independent, cap, initial, b);
    assert(std::isfinite(ea) && ea == eb);
    assert(a.num_floats() == b.num_floats());
    for (sz i = 0; i < a.num_floats(); ++i) assert(std::isfinite(a(i)) && a(i) == b(i));
    assert(actual.coords.size() == expected.coords.size());
    for (sz i = 0; i < actual.coords.size(); ++i)
        for (sz j = 0; j < 3; ++j) assert(actual.coords[i][j] == expected.coords[i][j]);
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string base = "tests/data/legacy_run/";
    const std::string rigid = base + "proteins/structures/AF-Q96LA5-F1-model_v4.pdbqt";
    const std::string first = base + "batch_1/molecule2_cleaned.pdbqt";
    const std::string second = base + "batch_1/molecule5_cleaned.pdbqt";
    const std::string bad = std::string(argv[1]) + "/invalid.pdbqt";
    const std::string flex = std::string(argv[1]) + "/flex.pdbqt";
    std::ofstream(bad) << "INVALID\n";
    {
        std::ifstream input(first);
        std::ofstream output(flex);
        output << "BEGIN_RES LIG A 1\n";
        for (std::string line; std::getline(input, line);)
            if (line.find("TORSDOF") != 0) output << line << '\n';
        output << "END_RES LIG A 1\n";
    }
    everything terms;
    weighted_terms weights(&terms, {-0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 5 * 0.05846 / 0.1 - 1});
    precalculate prec(weights);
    grid_dims gd;
    for (auto& dim : gd) {
        dim.begin = -10;
        dim.end = 10;
        dim.n = 8;
    }

    using Groups = std::vector<std::vector<std::string>>;
    for (bool flexible : {false, true}) {
        boost::optional<std::string> side;
        if (flexible) side = flex;
        Groups names{{bad}, {first}, {second, bad}, {second}, {first}};
        std::vector<std::string> outputs{"bad", "one", "bad2", "two", "three"};
        std::ostringstream errors;
        reads = 0;
        auto models = parse_batch(rigid, side, names, outputs, errors);
        assert(reads == 1 && errors.str().find(bad) != std::string::npos);
        assert(models.size() == 3 && names == Groups({{first}, {second}, {first}}));
        assert(outputs == std::vector<std::string>({"one", "two", "three"}));
        auto caches = non_cache::for_batch(models, gd, prec, 1e6);
        assert(caches.size() == models.size());
        for (sz i = 0; i < models.size(); ++i) {
            assert((models[i].num_flex() != 0) == flexible);
            if (i) assert((&caches[0].index() == &caches[i].index()) == !flexible);
            model expected = flexible ? read_receptor(path(rigid), path(flex)) : read_receptor(path(rigid));
            expected.append(parse_ligand_pdbqt(path(names[i][0])));
            compare(models[i], expected, caches[i], gd, prec);
        }
        caches[0].slope = 123;
        assert(caches[1].slope == 1e6);
        auto moved = std::move(models[0]);
        moved.coords[0][0] += 1;
        assert(moved.coords[0][0] != models[2].coords[0][0]);
        if (!flexible) {
            models[0] = std::move(moved);
            models[1].grid_atoms[0].coords[0] += 0.00001;
            try {
                non_cache::for_batch(models, gd, prec, 1e6);
                assert(false);
            } catch (const std::invalid_argument&) {}
        }
    }

    reads = 0;
    Groups names;
    std::vector<std::string> outputs;
    std::ostringstream errors;
    assert(parse_batch(bad, boost::none, names, outputs, errors).empty() && reads == 0);
    names = {{first}, {second}};
    outputs = {"one", "two"};
    assert(parse_batch(bad, boost::none, names, outputs, errors).empty() && reads == 1);
    assert(names.empty() && outputs.empty());
    assert(errors.str().find(bad) != errors.str().rfind(bad));
    names = {{first, second}};
    outputs = {"both"};
    assert(parse_batch(boost::none, boost::none, names, outputs, errors).front().num_ligands() == 2);
    assert(reads == 1);
    try {
        parse_batch(bad + ".missing", boost::none, names, outputs, errors);
        assert(false);
    } catch (const file_error&) {}
}
