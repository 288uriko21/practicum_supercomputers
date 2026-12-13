#include <mpi.h>
#include <cuda_runtime.h>
#include <stdio.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int count = 0;
    cudaError_t error = cudaGetDeviceCount(&count);

    if (error == cudaSuccess) {
        printf("Rank %d: visible GPUs = %d\n", rank, count);
    } else {
        fprintf(stderr, "Rank %d: %s\n", rank, cudaGetErrorString(error));
    }

    MPI_Finalize();

    if (error != cudaSuccess || count == 0) return 1;
    return 0;
}
