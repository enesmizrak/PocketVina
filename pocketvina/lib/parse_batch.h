#pragma once

#include <boost/optional.hpp>
#include <ostream>
#include <string>
#include <utility>
#include <vector>
#include "parse_error.h"
#include "parse_pdbqt.h"

// Keep names and outputs aligned with the models that parsed successfully.
inline std::vector<model> parse_batch(const boost::optional<std::string>& rigid,
                                      const boost::optional<std::string>& flex,
                                      std::vector<std::vector<std::string>>& groups,
                                      std::vector<std::string>& outputs, std::ostream& errors) {
    VINA_CHECK(groups.size() == outputs.size());
    if (groups.empty()) return {};

    auto report = [&](const parse_error& e) {
        errors << "\nParse error on line " << e.line << " in file \"" << e.file.string() << "\": " << e.reason << '\n';
    };
    boost::optional<model> receptor;
    if (rigid) {
        try {
            receptor = flex ? parse_receptor_pdbqt(path(*rigid), path(*flex)) : parse_receptor_pdbqt(path(*rigid));
        } catch (const parse_error& e) {
            // Preserve the per-input diagnostics without reading the same invalid file again.
            for (sz i = 0; i < groups.size(); ++i) report(e);
            groups.clear();
            outputs.clear();
            return {};
        }
    }

    std::vector<model> models;
    models.reserve(groups.size());
    for (sz i = 0; i < groups.size(); ++i) {
        const auto& names = groups[i];
        VINA_CHECK(!names.empty());
        try {
            // append changes atom indices and bonds, so each group needs a private model.
            model next = receptor ? *receptor : parse_ligand_pdbqt(path(names.front()));
            for (sz j = receptor ? 0 : 1; j < names.size(); ++j)
                next.append(parse_ligand_pdbqt(path(names[j])));
            const sz dest = models.size();
            models.push_back(std::move(next));
            if (dest != i) {
                groups[dest].swap(groups[i]);
                outputs[dest].swap(outputs[i]);
            }
        } catch (const parse_error& e) {
            report(e);
        }
    }
    groups.resize(models.size());
    outputs.resize(models.size());
    return models;
}
