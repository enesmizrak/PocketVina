void get_heavy_atom_movable_coords(output_type_cl* tmp, const m_cl* m, ligand_atom_coords_cl* coords) {
	int counter = 0;
	for (int i = 0; i < m->m_num_movable_atoms; i++) {
		if (m->atoms[i].types[0] != EL_TYPE_H) {
			for (int j = 0; j < 3; j++)coords->coords[counter][j] = m->m_coords.coords[i][j];
			counter++;
		}
		else {
			//printf("\n kernel2: removed H atom coords in get_heavy_atom_movable_coords()!");
		}
	}
	//assign 0 for others
	for (int i = counter; i < MAX_NUM_OF_ATOMS; i++) {
		for (int j = 0; j < 3; j++)coords->coords[i][j] = 0;
	}
}


//Generate a random number according to step
float generate_n(__global const float* pi_map, const int step) {
	return fabs(pi_map[step]) / M_PI;
}

bool metropolis_accept(float old_f, float new_f, float temperature, float n) {
	if (new_f < old_f)return true;
	const float acceptance_probability = exp((old_f - new_f) / temperature);
	bool res = n < acceptance_probability;
	return n < acceptance_probability;
}

__kernel
void kernel2(
				const		__global		output_type_cl*			ric,
							__global		m_cl*					mg,
							__global const		pre_cl*					pre,
							__global const		grids_cl*				grids,
							__global const		random_maps*			random_maps,
							__global		ligand_atom_coords_cl*	coords,
							__global		output_type_cl*			results,
				const		__global		mis_cl*					mis,
				const						int						torsion_size,
				const						int						search_depth,
				const						int						max_bfgs_steps,
                            __global const float* payload
) {
#ifdef PV_AMD
	// get_global_id includes the dispatch offset. Each lane owns its input and output.
	const int gll = get_global_id(0);
	if (gll >= mis->thread) return;
#else
	// Step by the actual 2D launch size, independent of the device's work-group limits.
	const size_t stride = get_global_size(0) * get_global_size(1);
	for (size_t gll = get_global_linear_id(); gll < (size_t)mis->thread; gll += stride)
#endif
	{
		// A work-item can serve several lanes. Each starts with independent state.
		float best_e = INFINITY;
		output_type_cl best_out = {0};
		best_out.e = INFINITY;
		ligand_atom_coords_cl best_coords = {0};

		// All lanes use the same immutable pair table. Keep it in global
		// memory rather than copying all MAX_NUM_OF_LIG_PAIRS entries.
		m_cl m;
		m.m_num_movable_atoms = mg->m_num_movable_atoms;
		m.ligand.rigid = mg->ligand.rigid;
		m.m_coords = mg->m_coords;
		for (int i = 0; i < m.m_num_movable_atoms; ++i)
			m.atoms[i] = mg->atoms[i];

		output_type_cl tmp = ric[gll];

		change_cl g = {0};

		output_type_cl candidate;

		for (int step = 0; step < search_depth; step++) {
			candidate = tmp;

			int map_index = (step + (ulong)gll * search_depth) % MAX_NUM_OF_RANDOM_MAP;
			mutate_conf_cl(	map_index,
							&candidate,
							random_maps->int_map,
							random_maps->sphere_map,
							random_maps->pi_map,
							mg->ligand.begin,
							mg->ligand.end,
							m.atoms,
							&m.m_coords,
							m.ligand.rigid.origin[0],
							mis->epsilon_fl,
							mis->mutation_amplitude,
							torsion_size
			);
			rilc_bfgs(&candidate, &g, &m, &mg->ligand.pairs, pre, grids, payload, mis, torsion_size, max_bfgs_steps);

			float n = generate_n(random_maps->pi_map, map_index);

			if (step == 0 || metropolis_accept(tmp.e, candidate.e, 1.2, n)) {

				tmp = candidate;

				set(&tmp, &m.ligand.rigid, &m.m_coords,
					m.atoms, m.m_num_movable_atoms, mis->epsilon_fl);

				if (tmp.e < best_e) {
					rilc_bfgs(&tmp, &g, &m, &mg->ligand.pairs, pre, grids, payload, mis, torsion_size, max_bfgs_steps);

					// set
					if (tmp.e < best_e) {
						set(&tmp, &m.ligand.rigid, &m.m_coords,
							m.atoms, m.m_num_movable_atoms, mis->epsilon_fl);

						best_out = tmp;
						get_heavy_atom_movable_coords(&best_out, &m, &best_coords); // get coords
						best_e = tmp.e;
					}

				}
			}
		}

#ifdef PV_AMD
		// Leave the host sentinel intact if the lane never produced a result.
		if (!isfinite(best_e)) return;
#endif
		// write the best conformation back to CPU
		results[gll] = best_out;
		coords[gll] = best_coords;
	}
}
