#include <mpi.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <vector>

__global__ void coefficients(int M, int N, double h_1, double h_2, double epsilon,
                             double *D, double *B, double *p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int i = k / (N + 1);
    int j = k % (N + 1);
    if (i > M) return;
    if (i == 0 || i == M || j == 0 || j == N) {
        D[k] = 0;
        B[k] = 0;
        p[k] = 0;
        return;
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
    p[k] = B[k] / D[k];
}

__global__ void multiply(int M, int N, double h_1, double h_2,
                         const double *D, const double *p, double *A_p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = N + 1;
    int i = k / stride;
    int j = k % stride;
    if (i > M) return;
    if (i == 0 || i == M || j == 0 || j == N) {
        A_p[k] = 0;
        return;
    }

    A_p[k] = D[k] * p[k]
           - (p[k - stride] + p[k + stride]) / (h_1 * h_1)
           - (p[k - 1] + p[k + 1]) / (h_2 * h_2);
}

__global__ void dot_parts(const double *u, const double *v, int cells,
                          double *partial, int parts) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= parts) return;
    double sum = 0;
    for (size_t i = k; i < (size_t)cells; i += parts) {
        sum += u[i] * v[i];
    }
    partial[k] = sum;
}

__global__ void sum_parts(double *partial, int count, int parts, double area) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= parts) return;
    double sum = 0;
    for (int i = k; i < count; i += parts) {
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

double dot_gpu(const double *u, const double *v, int cells, double area, double *partial) {
    int threads = 128;
    int count = (cells - 1) / 32 + 1;
    int blocks = (count - 1) / threads + 1;
    dot_parts<<<blocks, threads>>>(u, v, cells, partial, count);
    check_cuda(cudaGetLastError());

    do {
        int parts = (count - 1) / 32 + 1;
        blocks = (parts - 1) / threads + 1;
        sum_parts<<<blocks, threads>>>(partial, count, parts, area);
        check_cuda(cudaGetLastError());
        count = parts;
    } while (count > 1);

    double result;
    check_cuda(cudaMemcpy(&result, partial, sizeof(double), cudaMemcpyDeviceToHost));
    return result;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int count = 0;
    cudaError_t error = cudaGetDeviceCount(&count);

    int gpu = 0;
    if (count > 1) gpu = rank;

    char pci[32];

    if (error == cudaSuccess && count > 0) {
        error = cudaSetDevice(gpu);
        if (error == cudaSuccess) {
            error = cudaDeviceGetPCIBusId(pci, sizeof(pci), gpu);
        }
    }

    if (error != cudaSuccess) {
        fprintf(stderr, "Rank %d: %s\n", rank, cudaGetErrorString(error));
    } else if (count == 0) {
        fprintf(stderr, "Rank %d: no GPU\n", rank);
    } else {
        printf("Rank %d: GPU %d, PCI %s\n", rank, gpu, pci);
    }

    if (rank == 0 && count > 0 && error == cudaSuccess) {
        int M, N;
        if (scanf("%d %d", &M, &N) != 2 || M < 2 || N < 2 ||
            (M + 1LL) * (N + 1LL) > INT_MAX) {
            fprintf(stderr, "Expected grid size M N\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }

        double h_1 = 6.0 / M;
        double h_2 = 6.0 / N;
        double h = h_1;
        if (h_2 > h) h = h_2;
        double epsilon = h * h;
        int cells = (M + 1) * (N + 1);
        size_t bytes = (size_t)cells * sizeof(double);
        double *D, *B, *p, *A_p, *partial;
        int parts = (cells - 1) / 32 + 1;
        check_cuda(cudaMalloc((void**)&D, bytes));
        check_cuda(cudaMalloc((void**)&B, bytes));
        check_cuda(cudaMalloc((void**)&p, bytes));
        check_cuda(cudaMalloc((void**)&A_p, bytes));
        check_cuda(cudaMalloc((void**)&partial, parts * sizeof(double)));

        int threads = 128;
        int blocks = (cells - 1) / threads + 1;
        coefficients<<<blocks, threads>>>(M, N, h_1, h_2, epsilon, D, B, p);
        check_cuda(cudaGetLastError());
        multiply<<<blocks, threads>>>(M, N, h_1, h_2, D, p, A_p);
        check_cuda(cudaGetLastError());
        double area = h_1 * h_2;
        double rz = dot_gpu(B, p, cells, area, partial);
        double Ap_p = dot_gpu(A_p, p, cells, area, partial);

        std::vector<double> D_host(cells), B_host(cells), Ap_host(cells);
        check_cuda(cudaMemcpy(&D_host[0], D, bytes, cudaMemcpyDeviceToHost));
        check_cuda(cudaMemcpy(&B_host[0], B, bytes, cudaMemcpyDeviceToHost));
        check_cuda(cudaMemcpy(&Ap_host[0], A_p, bytes, cudaMemcpyDeviceToHost));
        check_cuda(cudaFree(partial));
        check_cuda(cudaFree(A_p));
        check_cuda(cudaFree(p));
        check_cuda(cudaFree(B));
        check_cuda(cudaFree(D));

        double max_D = 0, max_B = 0;
        std::vector<double> D_cpu(cells), p_cpu(cells, 0.0);
        double rz_cpu = 0;
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j < N; ++j) {
                double x_i = -3 + i * h_1;
                double y_j = -3 + j * h_2;
                double x_left = x_i - h_1 / 2;
                double y_top = y_j + h_2 / 2;
                int inside = 0;
                for (int a = 0; a < 20; ++a) {
                    for (int b = 0; b < 20; ++b) {
                        double x = x_left + (a + 0.5) * h_1 / 20;
                        double y = y_top - (b + 0.5) * h_2 / 20;
                        double dy = fabs(y) - 2;
                        if (x * x + y * y < 4 && x * x + dy * dy > 1) ++inside;
                    }
                }
                double F = inside / 400.0;
                double Q = (1 - F) / (epsilon * epsilon);
                double D_ref = 2 / (h_1 * h_1) + 2 / (h_2 * h_2) + Q;
                double B_ref = F + Q * sin(x_i + y_j);
                if (i == 1)     B_ref += sin(-3 + y_j) / (h_1 * h_1);
                if (i == M - 1) B_ref += sin( 3 + y_j) / (h_1 * h_1);
                if (j == 1)     B_ref += sin(x_i - 3) / (h_2 * h_2);
                if (j == N - 1) B_ref += sin(x_i + 3) / (h_2 * h_2);

                int k = i * (N + 1) + j;
                D_cpu[k] = D_ref;
                p_cpu[k] = B_ref / D_ref;
                rz_cpu += B_ref * p_cpu[k];
                double diff_D = fabs(D_host[k] - D_ref);
                double diff_B = fabs(B_host[k] - B_ref);
                if (!isfinite(diff_D) || !isfinite(diff_B)) {
                    fprintf(stderr, "Invalid coefficient at (%d, %d)\n", i, j);
                    MPI_Abort(MPI_COMM_WORLD, 1);
                    return 1;
                }
                if (diff_D > max_D) max_D = diff_D;
                if (diff_B > max_B) max_B = diff_B;
            }
        }
        printf("Max |D_gpu - D_cpu|: %.12g\n", max_D);
        printf("Max |B_gpu - B_cpu|: %.12g\n", max_B);

        double max_Ap = 0, Ap_p_cpu = 0;
        int stride = N + 1;
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j < N; ++j) {
                int k = i * stride + j;
                double Ap_ref = D_cpu[k] * p_cpu[k]
                    - (p_cpu[(i - 1) * stride + j] + p_cpu[(i + 1) * stride + j]) / (h_1 * h_1)
                    - (p_cpu[i * stride + j - 1] + p_cpu[i * stride + j + 1]) / (h_2 * h_2);
                double diff = fabs(Ap_host[k] - Ap_ref);
                if (!isfinite(diff)) {
                    fprintf(stderr, "Invalid Ap at (%d, %d)\n", i, j);
                    MPI_Abort(MPI_COMM_WORLD, 1);
                    return 1;
                }
                if (diff > max_Ap) max_Ap = diff;
                Ap_p_cpu += Ap_ref * p_cpu[k];
            }
        }
        rz_cpu *= area;
        Ap_p_cpu *= area;
        printf("Max |Ap_gpu - Ap_cpu|: %.12g\n", max_Ap);
        printf("(B,p): GPU=%.12g CPU=%.12g diff=%.12g\n", rz, rz_cpu, fabs(rz - rz_cpu));
        printf("(Ap,p): GPU=%.12g CPU=%.12g diff=%.12g\n", Ap_p, Ap_p_cpu, fabs(Ap_p - Ap_p_cpu));
        if (!(Ap_p > 0) || !(Ap_p_cpu > 0) || !isfinite(Ap_p) || !isfinite(rz)) {
            fprintf(stderr, "Invalid scalar product for alpha\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        double alpha = rz / Ap_p;
        double alpha_cpu = rz_cpu / Ap_p_cpu;
        printf("alpha: %.12g CPU=%.12g diff=%.12g\n", alpha, alpha_cpu, fabs(alpha - alpha_cpu));
    }

    MPI_Finalize();

    if (error != cudaSuccess || count == 0) return 1;
    return 0;
}
