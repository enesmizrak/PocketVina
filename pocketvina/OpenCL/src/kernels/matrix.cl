// Column-major rotation matrix.
typedef struct {
    float data[9];
} matrix;

inline void matrix_set_element(matrix* m, int dim, int x, int y, float value) {
    m->data[x + y * dim] = value;
}
