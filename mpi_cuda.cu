#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <time.h>
#include <vector>

enum { INITIALIZATION, SOLVE, CHECK_RESIDUAL, SAVE_FIELD, GPU_CLEANUP,
       COEFFICIENTS, MULTIPLY, UPDATE, DIRECTION, RESTART, DOT_PARTS, SUM_PARTS, RESIDUAL,
       TO_GPU, FROM_GPU, HALO, COLLECTIVES, TIME_COUNT };
double times[TIME_COUNT] = {};

double timer() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

__global__ void coefficients(int M, int N, int rows, int cols, int first, bool split_y,
                             double h_1, double h_2, double epsilon,
                             double *D, double *B, double *w, double *r, double *z, double *p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int row = k / (cols + 2);
    int col = k % (cols + 2);
    if (row > rows + 1) return;
    w[k] = 0;
    if (row == 0 || row == rows + 1 || col == 0 || col == cols + 1) {
        D[k] = 0;
        B[k] = 0;
        r[k] = 0;
        z[k] = 0;
        p[k] = 0;
        return;
    }

    int i = first + row - 1;
    int j = col;
    if (split_y) {
        i = col;
        j = first + row - 1;
    }
    double x_i = -3 + i * h_1;
    double y_j = -3 + j * h_2;
    double x_left = x_i - h_1 / 2;
    double y_top = y_j + h_2 / 2;
    int count = 0;
    for (int i_small = 0; i_small < 20; ++i_small) {
        for (int j_small = 0; j_small < 20; ++j_small) {
            double x = x_left + (i_small + 0.5) * h_1 / 20;
            double y = y_top - (j_small + 0.5) * h_2 / 20;
            double dy = fabs(y) - 2;
            if (x * x + y * y < 4 && x * x + dy * dy > 1) ++count;
        }
    }

    double F_i_j = count / 400.0;
    double Q_i_j = (1 - F_i_j) / (epsilon * epsilon);
    D[k] = 2 / (h_1 * h_1) + 2 / (h_2 * h_2) + Q_i_j;
    B[k] = F_i_j + Q_i_j * sin(x_i + y_j);
    if (i == 1)     B[k] += sin(-3 + y_j) / (h_1 * h_1);
    if (i == M - 1) B[k] += sin( 3 + y_j) / (h_1 * h_1);
    if (j == 1)     B[k] += sin(x_i - 3) / (h_2 * h_2);
    if (j == N - 1) B[k] += sin(x_i + 3) / (h_2 * h_2);
    r[k] = B[k];
    z[k] = r[k] / D[k];
    p[k] = z[k];
}

__global__ void multiply(int rows, int cols, int dx, int dy, double h_1, double h_2,
                         const double *D, const double *p, double *A_p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int row = k / (cols + 2);
    int col = k % (cols + 2);
    if (row > rows + 1) return;
    if (row == 0 || row == rows + 1 || col == 0 || col == cols + 1) {
        A_p[k] = 0;
        return;
    }

    A_p[k] = D[k] * p[k]
           - (p[k - dx] + p[k + dx]) / (h_1 * h_1)
           - (p[k - dy] + p[k + dy]) / (h_2 * h_2);
}

__global__ void update(int cells, double alpha, const double *D, const double *p,
                       const double *A_p, double *w, double *w_old, double *r, double *z) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= cells) return;
    w_old[k] = w[k];
    if (D[k] == 0) return;
    double change = alpha * p[k];
    w[k] += change;
    r[k] -= alpha * A_p[k];
    z[k] = r[k] / D[k];
}

__global__ void direction(int cells, const double *D, const double *z, double beta, double *p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < cells && D[k] != 0) p[k] = z[k] + beta * p[k];
}

__global__ void restart(int cells, const double *D, const double *B, const double *A_old,
                        const double *w_old, double *w, double *r, double *z, double *p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= cells || D[k] == 0) return;
    w[k] = w_old[k];
    r[k] = B[k] - A_old[k];
    z[k] = r[k] / D[k];
    p[k] = z[k];
}

__global__ void residual(int cells, const double *B, double *A_w) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < cells) A_w[k] = fabs(B[k] - A_w[k]);
}

__global__ void dot_parts(const double *u, const double *v, int nodes, int cols,
                          double *partial, int parts) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= parts) return;
    double sum = 0;
    for (size_t q = k; q < (size_t)nodes; q += parts) {
        int row = (int)q / cols + 1;
        int col = (int)q % cols + 1;
        int index = row * (cols + 2) + col;
        sum += u[index] * v[index];
    }
    partial[k] = sum;
}

__global__ void sum_parts(double *partial, int count, int parts, double area) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= parts) return;
    double sum = 0;
    for (size_t i = k; i < (size_t)count; i += parts) {
        sum += partial[i];
    }
    if (parts == 1) sum *= area;
    partial[k] = sum;
}

void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(error));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

void finish_kernel(int stage, double start) {
    check_cuda(cudaGetLastError());
    check_cuda(cudaDeviceSynchronize());
    times[stage] += timer() - start;
}

double sum_gpu(double *partial, int count, double scale) {
    int threads = 128;
    double start = timer();
    do {
        int parts = (count - 1) / 32 + 1;
        int blocks = (parts - 1) / threads + 1;
        sum_parts<<<blocks, threads>>>(partial, count, parts, scale);
        check_cuda(cudaGetLastError());
        count = parts;
    } while (count > 1);
    check_cuda(cudaDeviceSynchronize());
    times[SUM_PARTS] += timer() - start;

    double result;
    start = timer();
    check_cuda(cudaMemcpy(&result, partial, sizeof(double), cudaMemcpyDeviceToHost));
    times[FROM_GPU] += timer() - start;
    return result;
}

double dot_gpu(const double *u, const double *v, int nodes, int cols, double area, double *partial) {
    double local = 0;
    double start;
    if (nodes > 0) {
        int threads = 128;
        int count = (nodes - 1) / 32 + 1;
        int blocks = (count - 1) / threads + 1;
        start = timer();
        dot_parts<<<blocks, threads>>>(u, v, nodes, cols, partial, count);
        finish_kernel(DOT_PARTS, start);
        local = sum_gpu(partial, count, area);
    }
    double total;
    start = timer();
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    times[COLLECTIVES] += timer() - start;
    return total;
}

void exchange(double *v, int rows, int cols, int rank, int active, double *send, double *recv) {
    if (rows == 0) return;
    int stride = cols + 2;
    size_t bytes = cols * sizeof(double);
    for (int side = -1; side <= 1; side += 2) {
        int neighbor = rank + side;
        if (neighbor < 0 || neighbor >= active) continue;
        int send_row = (side == -1) ? 1 : rows;
        int recv_row = (side == -1) ? 0 : rows + 1;
        double start = timer();
        check_cuda(cudaMemcpy(send, v + send_row * stride + 1, bytes, cudaMemcpyDeviceToHost));
        times[FROM_GPU] += timer() - start;
        start = timer();
        MPI_Sendrecv(send, cols, MPI_DOUBLE, neighbor, 0,
                     recv, cols, MPI_DOUBLE, neighbor, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        times[HALO] += timer() - start;
        start = timer();
        check_cuda(cudaMemcpy(v + recv_row * stride + 1, recv, bytes, cudaMemcpyHostToDevice));
        check_cuda(cudaDeviceSynchronize());
        times[TO_GPU] += timer() - start;
    }
}

int main(int argc, char **argv) {
    double program_start = timer();
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int count = 0;
    check_cuda(cudaGetDeviceCount(&count));
    if (count == 0) {
        fprintf(stderr, "Rank %d: no GPU\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int gpu = 0;
    if (count > 1) gpu = rank;
    check_cuda(cudaSetDevice(gpu));

    char pci[32];
    check_cuda(cudaDeviceGetPCIBusId(pci, sizeof(pci), gpu));
    printf("Rank %d: GPU %d, PCI %s\n", rank, gpu, pci);

    if (argc > 2) {
        fprintf(stderr, "Usage: mpi_cuda [field.txt]\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int M, N;
    if (rank == 0) {
        if (scanf("%d %d", &M, &N) != 2 || M < 2 || N < 2 ||
            (M + 1LL) * (N + 1LL) > INT_MAX) {
            fprintf(stderr, "Expected grid size M N\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    double start = timer();
    MPI_Bcast(&M, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    times[COLLECTIVES] += timer() - start;

    double h_1 = 6.0 / M;
    double h_2 = 6.0 / N;
    double h = h_1;
    if (h_2 > h) h = h_2;
    double epsilon = h * h;
    bool split_y = N > M;
    int total_rows = (split_y ? N : M) - 1;
    int cols = (split_y ? M : N) - 1;
    int base = total_rows / size;
    int extra = total_rows % size;
    int rows = base;
    if (rank < extra) rows++;
    int first = 1 + rank * base + std::min(rank, extra);
    int active = std::min(size, total_rows);
    int stride = cols + 2;
    int dx = split_y ? 1 : stride;
    int dy = split_y ? stride : 1;
    int cells = (rows + 2) * stride;
    int nodes = rows * cols;
    std::vector<double> send(cols), recv(cols);
    size_t bytes = (size_t)cells * sizeof(double);
    double *D, *B, *w, *w_old, *r, *z, *p, *A_p, *partial;
    int parts = (cells - 1) / 32 + 1;
    check_cuda(cudaMalloc((void**)&D, bytes));
    check_cuda(cudaMalloc((void**)&B, bytes));
    check_cuda(cudaMalloc((void**)&w, bytes));
    check_cuda(cudaMalloc((void**)&w_old, bytes));
    check_cuda(cudaMalloc((void**)&r, bytes));
    check_cuda(cudaMalloc((void**)&z, bytes));
    check_cuda(cudaMalloc((void**)&p, bytes));
    check_cuda(cudaMalloc((void**)&A_p, bytes));
    check_cuda(cudaMalloc((void**)&partial, parts * sizeof(double)));

    int threads = 128;
    int blocks = (cells - 1) / threads + 1;
    start = timer();
    coefficients<<<blocks, threads>>>(M, N, rows, cols, first, split_y, h_1, h_2, epsilon,
                                      D, B, w, r, z, p);
    finish_kernel(COEFFICIENTS, start);
    start = timer();
    MPI_Barrier(MPI_COMM_WORLD);
    times[COLLECTIVES] += timer() - start;
    double solve_start = timer();
    times[INITIALIZATION] = solve_start - program_start;

    double area = h_1 * h_2;
    double rz = dot_gpu(r, z, nodes, cols, area, partial);
    double J = 0;
    int iterations = 0;
    int interior = (M - 1) * (N - 1);
    bool success = (rz == 0);

    while (!success && iterations < interior) {
        exchange(p, rows, cols, rank, active, &send[0], &recv[0]);
        start = timer();
        multiply<<<blocks, threads>>>(rows, cols, dx, dy, h_1, h_2, D, p, A_p);
        finish_kernel(MULTIPLY, start);
        double Ap_p = dot_gpu(A_p, p, nodes, cols, area, partial);
        if (!(Ap_p > 0) || !isfinite(Ap_p)) {
            fprintf(stderr, "Invalid (Ap,p)\n");
            break;
        }
        double alpha = rz / Ap_p;
        start = timer();
        update<<<blocks, threads>>>(cells, alpha, D, p, A_p, w, w_old, r, z);
        finish_kernel(UPDATE, start);
        iterations++;

        double norm_delta_w = fabs(alpha) * sqrt(dot_gpu(p, p, nodes, cols, area, partial));
        double Bw = dot_gpu(B, w, nodes, cols, area, partial);
        double rw = dot_gpu(r, w, nodes, cols, area, partial);
        double J_new = -0.5 * (Bw + rw);

        if (J_new > J + 1e-12 * (1 + fabs(J))) {
            exchange(w_old, rows, cols, rank, active, &send[0], &recv[0]);
            start = timer();
            multiply<<<blocks, threads>>>(rows, cols, dx, dy, h_1, h_2, D, w_old, A_p);
            finish_kernel(MULTIPLY, start);
            start = timer();
            restart<<<blocks, threads>>>(cells, D, B, A_p, w_old, w, r, z, p);
            finish_kernel(RESTART, start);
            rz = dot_gpu(r, z, nodes, cols, area, partial);
            Bw = dot_gpu(B, w, nodes, cols, area, partial);
            rw = dot_gpu(r, w, nodes, cols, area, partial);
            J = -0.5 * (Bw + rw);
            success = (rz == 0);
            continue;
        }

        J = J_new;
        double rz_new = dot_gpu(r, z, nodes, cols, area, partial);
        success = (norm_delta_w < 1e-8 || rz_new == 0);
        if (success) break;
        double beta = rz_new / rz;
        start = timer();
        direction<<<blocks, threads>>>(cells, D, z, beta, p);
        finish_kernel(DIRECTION, start);
        rz = rz_new;
    }

    double residual_start = timer();
    times[SOLVE] = residual_start - solve_start;
    exchange(w, rows, cols, rank, active, &send[0], &recv[0]);
    start = timer();
    multiply<<<blocks, threads>>>(rows, cols, dx, dy, h_1, h_2, D, w, A_p);
    finish_kernel(MULTIPLY, start);
    start = timer();
    residual<<<blocks, threads>>>(cells, B, A_p);
    finish_kernel(RESIDUAL, start);
    double local_residual = sum_gpu(A_p, cells, 1.0);
    double total_residual = 0;
    start = timer();
    MPI_Reduce(&local_residual, &total_residual, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    times[COLLECTIVES] += timer() - start;
    times[CHECK_RESIDUAL] = timer() - residual_start;

    if (argc == 2) {
        double save_start = timer();
        std::vector<double> strip(std::max(nodes, 1));
        size_t row_bytes = cols * sizeof(double);
        if (rows > 0) {
            start = timer();
            check_cuda(cudaMemcpy2D(&strip[0], row_bytes, w + stride + 1, stride * sizeof(double),
                                    row_bytes, rows, cudaMemcpyDeviceToHost));
            times[FROM_GPU] += timer() - start;
        }
        std::vector<int> counts(size), offsets(size);
        for (int who = 0; who < size; ++who) {
            counts[who] = (base + (who < extra)) * cols;
            offsets[who] = (who * base + std::min(who, extra)) * cols;
        }
        std::vector<double> field;
        if (rank == 0) field.resize(interior);
        start = timer();
        MPI_Gatherv(&strip[0], nodes, MPI_DOUBLE, rank == 0 ? &field[0] : 0,
                    &counts[0], &offsets[0], MPI_DOUBLE, 0, MPI_COMM_WORLD);
        times[COLLECTIVES] += timer() - start;

        if (rank == 0) {
            FILE *file = fopen(argv[1], "w");
            if (!file) {
                perror(argv[1]);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            for (int i = 1; i < M; ++i) {
                for (int j = 1; j < N; ++j) {
                    int index = split_y ? (j - 1) * cols + i - 1 : (i - 1) * cols + j - 1;
                    fprintf(file, "%d %d %.17g\n", i, j, field[index]);
                }
            }
            if (ferror(file) || fclose(file) != 0) {
                perror(argv[1]);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        times[SAVE_FIELD] = timer() - save_start;
    }

    double cleanup_start = timer();
    check_cuda(cudaFree(partial));
    check_cuda(cudaFree(A_p));
    check_cuda(cudaFree(p));
    check_cuda(cudaFree(z));
    check_cuda(cudaFree(r));
    check_cuda(cudaFree(w_old));
    check_cuda(cudaFree(w));
    check_cuda(cudaFree(B));
    check_cuda(cudaFree(D));
    times[GPU_CLEANUP] = timer() - cleanup_start;

    double max_time[TIME_COUNT];
    MPI_Reduce(times, max_time, TIME_COUNT, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    double finalize_start = timer();
    MPI_Finalize();
    double end = timer();
    if (rank == 0) {
        printf("Iterations: %d\n", iterations);
        printf("Mean residual: %.10g\n", total_residual / interior);
        if (!success) fprintf(stderr, "Solver did not converge\n");
        printf("Total time (rank 0): %.10g\n", end - program_start);
        printf("Finalization time (rank 0): %.10g\n", end - cleanup_start);
        printf("MPI_Finalize time (rank 0): %.10g\n", end - finalize_start);
        const char *names[TIME_COUNT] = {
            "Initialization time", "Time", "Residual check time", "Field output time", "GPU cleanup time",
            "GPU coefficients", "GPU multiply", "GPU update", "GPU direction", "GPU restart",
            "GPU dot parts", "GPU sum parts", "GPU residual", "Copy host to GPU", "Copy GPU to host",
            "MPI halo exchange", "MPI collectives"
        };
        for (int i = 0; i < TIME_COUNT; ++i) {
            printf("%s: %.10g\n", names[i], max_time[i]);
        }
    }

    if (!success) return 1;
    return 0;
}
