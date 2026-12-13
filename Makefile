ARCH = sm_60
HOST_COMP = mpicc

mpi_cuda: mpi_cuda.cu
	nvcc -arch=$(ARCH) -ccbin=$(HOST_COMP) -DOMPI_SKIP_MPICXX=1 mpi_cuda.cu -o mpi_cuda -lstdc++
