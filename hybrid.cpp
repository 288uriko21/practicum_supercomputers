#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <mpi.h>
#include <omp.h>

using namespace std;

int nx, ny;
int left_rank, right_rank, bottom_rank, top_rank;
double h_1, h_2;
vector<double> D, B, w, w_old, r, z, p, A_p;
MPI_Datatype column;

bool inside(double x, double y) {
    return x * x + y * y < 4 &&
           x * x + (fabs(y) - 2) * (fabs(y) - 2) > 1;
}

int first_interval(int total, int parts, int part) {
    int extra = part - (parts - total % parts);
    if (extra < 0) extra = 0;
    return part * (total / parts) + extra;
}

void multiply() {
    int stride = ny + 2;
    MPI_Sendrecv(&p[stride + 1], ny, MPI_DOUBLE, left_rank, 0,
                 &p[(nx + 1) * stride + 1], ny, MPI_DOUBLE, right_rank, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&p[nx * stride + 1], ny, MPI_DOUBLE, right_rank, 1,
                 &p[1], ny, MPI_DOUBLE, left_rank, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&p[stride + 1], 1, column, bottom_rank, 2,
                 &p[stride + ny + 1], 1, column, top_rank, 2,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&p[stride + ny], 1, column, top_rank, 3,
                 &p[stride], 1, column, bottom_rank, 3,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    #pragma omp parallel for schedule(static)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            int k = i * stride + j;
            A_p[k] = D[k] * p[k] - (p[k - stride] + p[k + stride]) / (h_1 * h_1)
                                 - (p[k - 1] + p[k + 1]) / (h_2 * h_2);
        }
    }
}

double sum_all(double local) {
    double sum;
    MPI_Allreduce(&local, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return sum;
}

double dot(const vector<double>& u, const vector<double>& v) {
    double sum = 0;
    #pragma omp parallel for schedule(static) reduction(+:sum)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            int k = i * (ny + 2) + j;
            sum += u[k] * v[k];
        }
    }
    return h_1 * h_2 * sum_all(sum);
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) cerr << "MPI_THREAD_FUNNELED required\n";
        MPI_Finalize();
        return 1;
    }

    int M = 0, N = 0, threads = 0;
    if (rank == 0) cin >> M >> N >> threads;
    MPI_Bcast(&threads, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&M, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (M < 2 || M > 800 || N < 2 || N > 1200 || threads < 1) {
        if (rank == 0) cerr << "Expected 2 <= M <= 800, 2 <= N <= 1200 and threads >= 1\n";
        MPI_Finalize();
        return 1;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    int px = 0, py = 0;
    double best_ratio = 3;
    for (int a = 1; a <= size; ++a) {
        if (size % a != 0) continue;
        int b = size / a;
        if (a > M - 1 || b > N - 1) continue;
        int min_x = M / a + 1, max_x = (M + a - 1) / a + 1;
        int min_y = N / b + 1, max_y = (N + b - 1) / b + 1;
        double ratio = double(max_x) / min_y;
        if (double(max_y) / min_x > ratio) ratio = double(max_y) / min_x;
        if (ratio <= 2 && ratio < best_ratio) {
            px = a;
            py = b;
            best_ratio = ratio;
        }
    }
    if (px == 0) {
        if (rank == 0) cerr << "No suitable rectangular process grid\n";
        MPI_Finalize();
        return 1;
    }

    int row = rank / py, col = rank % py;
    int start_x = first_interval(M, px, row);
    int start_y = first_interval(N, py, col);
    int end_x = first_interval(M, px, row + 1);
    int end_y = first_interval(N, py, col + 1);
    if (end_x == M) --end_x;
    if (end_y == N) --end_y;
    nx = end_x - start_x;
    ny = end_y - start_y;

    left_rank = row > 0 ? rank - py : MPI_PROC_NULL;
    right_rank = row + 1 < px ? rank + py : MPI_PROC_NULL;
    bottom_rank = col > 0 ? rank - 1 : MPI_PROC_NULL;
    top_rank = col + 1 < py ? rank + 1 : MPI_PROC_NULL;
    int length = (nx + 2) * (ny + 2);
    D.resize(length); B.resize(length);
    w.resize(length); w_old.resize(length);
    r.resize(length); z.resize(length); p.resize(length); A_p.resize(length);
    MPI_Type_vector(nx, 1, ny + 2, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);

    h_1 = 6.0 / M;
    h_2 = 6.0 / N;
    double h = h_1;
    if (h_2 > h) h = h_2;
    double epsilon = h * h;
    double delta = 1e-8;

    #pragma omp parallel for schedule(static)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            int k = i * (ny + 2) + j;
            int I = start_x + i, J = start_y + j;
            double x_i = -3 + I * h_1, y_j = -3 + J * h_2;
            double x_left = x_i - h_1 / 2, y_top = y_j + h_2 / 2;
            double count = 0;
            for (int ii = 0; ii < 20; ++ii) {
                for (int jj = 0; jj < 20; ++jj) {
                    double x = x_left + (ii + 0.5) * h_1 / 20;
                    double y = y_top - (jj + 0.5) * h_2 / 20;
                    if (inside(x, y)) ++count;
                }
            }
            double F_i_j = count / 400;
            double Q_i_j = (1 - F_i_j) / (epsilon * epsilon);
            D[k] = 2 / (h_1 * h_1) + 2 / (h_2 * h_2) + Q_i_j;
            B[k] = F_i_j + Q_i_j * sin(x_i + y_j);
            if (I == 1) B[k] += sin(-3 + y_j) / (h_1 * h_1);
            if (I == M - 1) B[k] += sin(3 + y_j) / (h_1 * h_1);
            if (J == 1) B[k] += sin(x_i - 3) / (h_2 * h_2);
            if (J == N - 1) B[k] += sin(x_i + 3) / (h_2 * h_2);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            int k = i * (ny + 2) + j;
            r[k] = B[k];
            z[k] = r[k] / D[k];
            p[k] = z[k];
        }
    }
    double rz = dot(r, z);
    double J = 0;
    int iterations = 0;
    bool success = rz == 0;
    while (!success && iterations < (M - 1) * (N - 1)) {
        multiply();
        double alpha = rz / dot(A_p, p);
        double norm_delta_w = 0, J_new = 0;
        #pragma omp parallel for schedule(static) reduction(+:norm_delta_w,J_new)
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                int k = i * (ny + 2) + j;
                w_old[k] = w[k];
                double delta_w = alpha * p[k];
                w[k] += delta_w;
                r[k] -= alpha * A_p[k];
                z[k] = r[k] / D[k];
                norm_delta_w += delta_w * delta_w;
                J_new += (B[k] + r[k]) * w[k];
            }
        }
        norm_delta_w = sqrt(h_1 * h_2 * sum_all(norm_delta_w));
        J_new = -0.5 * h_1 * h_2 * sum_all(J_new);
        ++iterations;
        if (J_new > J + 1e-12 * (1 + fabs(J))) {
            #pragma omp parallel for schedule(static)
            for (int i = 1; i <= nx; ++i) {
                for (int j = 1; j <= ny; ++j) {
                    int k = i * (ny + 2) + j;
                    w[k] = w_old[k];
                    p[k] = w[k];
                }
            }
            multiply();
            J = 0;
            #pragma omp parallel for schedule(static) reduction(+:J)
            for (int i = 1; i <= nx; ++i) {
                for (int j = 1; j <= ny; ++j) {
                    int k = i * (ny + 2) + j;
                    r[k] = B[k] - A_p[k];
                    z[k] = r[k] / D[k];
                    p[k] = z[k];
                    J += (B[k] + r[k]) * w[k];
                }
            }
            J = -0.5 * h_1 * h_2 * sum_all(J);
            rz = dot(r, z);
            success = rz == 0;
            continue;
        }
        J = J_new;
        double rz_new = dot(r, z);
        success = norm_delta_w < delta || rz_new == 0;
        if (success) break;
        double beta = rz_new / rz;
        #pragma omp parallel for schedule(static)
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                int k = i * (ny + 2) + j;
                p[k] = z[k] + beta * p[k];
            }
        }
        rz = rz_new;
    }

    double local_time = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&local_time, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        cout << setprecision(10);
        cout << "Iterations: " << iterations << '\n';
        cout << "Time: " << seconds << '\n';
    }
    MPI_Type_free(&column);
    MPI_Finalize();
    return success ? 0 : 1;
}
