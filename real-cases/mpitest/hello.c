// SPDX-License-Identifier: Apache-2.0
#include <mpi.h>
#include <stdio.h>
int main(int argc, char **argv) {
    int rank, size, len, token = 0;
    char host[MPI_MAX_PROCESSOR_NAME];
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(host, &len);
    MPI_Allreduce(&rank, &token, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    printf("rank %d of %d on %s, sum of ranks %d\n", rank, size, host, token);
    MPI_Finalize();
    return 0;
}
