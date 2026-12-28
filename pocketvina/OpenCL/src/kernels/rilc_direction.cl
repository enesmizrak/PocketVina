inline float find_change_index_read(const change_cl* g, int index, int lig_torsion_size) {
	if (index < 3)return g->position[index];
	index -= 3;
	if (index < 3)return g->orientation[index];
	index -= 3;
	if (index < lig_torsion_size)return g->lig_torsion[index];
	PV_PRINTF("\nKernel2:find_change_index_read() ERROR!"); // Shouldn't be here
	return -1;
}

inline void find_change_index_write(change_cl* g, int index, float data, int lig_torsion_size) {
	if (index < 3) { g->position[index] = data; return; }
	index -= 3;
	if (index < 3) { g->orientation[index] = data; return; }
	index -= 3;
	if (index < lig_torsion_size) { g->lig_torsion[index] = data; return; }
	PV_PRINTF("\nKernel2:find_change_index_write() ERROR!"); // Shouldn't be here
}

// Memory-one inverse BFGS applied to the negative gradient. The caller has
// already checked curvature. Keep the two projections in their original order.
inline void rilc_direction(change_cl* d, const float* s, const float* y,
                           float ys, float yy, int torsions) {
    const int n = 6 + torsions;
    float alpha = 0;
    for (int i = 0; i < n; ++i)
        alpha += s[i] * find_change_index_read(d, i, torsions);
    alpha /= ys;
    for (int i = 0; i < n; ++i) {
        const float q = find_change_index_read(d, i, torsions) - alpha * y[i];
        find_change_index_write(d, i, q, torsions);
    }
    for (int i = 0; i < n; ++i)
        find_change_index_write(d, i, find_change_index_read(d, i, torsions) * (ys / yy), torsions);
    float beta = 0;
    for (int i = 0; i < n; ++i)
        beta += y[i] * find_change_index_read(d, i, torsions);
    beta /= ys;
    for (int i = 0; i < n; ++i)
        find_change_index_write(d, i, find_change_index_read(d, i, torsions) + (alpha - beta) * s[i], torsions);
}
