#include <mpi.h>
#include <cuda_runtime.h>
#include <stdio.h>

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

    MPI_Finalize();

    if (error != cudaSuccess || count == 0) return 1;
    return 0;
}
