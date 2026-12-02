#ifndef HEAT_H
#define HEAT_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
#endif

#ifdef _OPENMP
  #include <omp.h>
#endif

#ifdef _MPI
  #include <mpi.h>
#endif

#define INDEX(i, j, N) ((i) * ((N) + 2) + (j))
// ================= Simulation Parameters default Values  =================
#define DEFAULT_N 256
#define DEFAULT_MAX_ITER 10000
#define DEFAULT_TOL 1e-4
#define DEFAULT_WARM_UP 15
#define DEFAULT_REPS 30
#define DEFAULT_BOUNDARY_TEMP 100.0

  // ================= Simulation Parameters Struct Data  ================
  typedef struct{
    int N;
    int max_iters;
    double tol;
    int warm_up;
    int reps;
    int num_threads;
  }SimParameters;

  // ================= Timing ============================
  static inline double now_sec(void) {
    #ifdef _OPENMP
        return omp_get_wtime();
    #else 
      #ifdef _MPI
          return MPI_Wtime();
      #else
          struct timespec ts;
          clock_gettime(CLOCK_MONOTONIC, &ts);
          return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
      #endif
    #endif
  }

//================= Common functions =================
  // ================= CLI Simulation's Argument Passing  ============================
  static inline SimParameters cli(int argc,char **argv){
    SimParameters p;
    p.N=(argc>1)?atoi(argv[1]):DEFAULT_N;
    p.max_iters=(argc>2)?atoi(argv[2]):DEFAULT_MAX_ITER;
    p.tol=(argc>3)?atof(argv[3]):DEFAULT_TOL;
    p.warm_up=(argc>4)?atoi(argv[4]):15;
    p.reps=(argc>5)?atoi(argv[5]):30;
    
    #ifdef _OPENMP
      p.num_threads=(argc>6)?atoi(argv[6]):omp_get_max_threads();
      omp_set_num_threads(p.num_threads);
    #else
      p.num_threads=1;
    
    #endif
    
    return p;
  }
  
  // ================= Video Print of Starting Simulation  =================
  static inline void print_banner(const SimParameters *p, int mpi_size, double mem_size_mb){
    int total_N=p->N+2;
    fprintf(stdout, "\n======================================================================\n");
    fprintf(stdout, "          2D HEAT EQUATION SIMULATION (JACOBI STENCIL)                \n");
    fprintf(stdout, "======================================================================\n");
    if(mpi_size>1){
      fprintf(stdout, " [*] Status: Program started successfully (%d MPI processes).\n", mpi_size);
    }else{
      fprintf(stdout, " [*] Status: Program started successfully (Threads: %d).\n", p->num_threads);
    }
    fprintf(stdout, " [*] Simulation Parameters:\n");
    fprintf(stdout, "     - Grid Size (N x N)           : %d x %d (Total with borders: %d x %d)\n", p->N, p->N, total_N, total_N);
    fprintf(stdout, "     - Max Iterations              : %d\n", p->max_iters);
    fprintf(stdout, "     - Convergence Tolerance       : %.1e\n", p->tol);
    fprintf(stdout, "     - Warm-up / Repetitions       : %d / %d\n", p->warm_up, p->reps);
    fprintf(stdout, "     - Allocated Memory (u + u_new): %.2f MB\n", mem_size_mb);
    fprintf(stdout, "----------------------------------------------------------------------\n");
  }
  
  // ================= Initialisation (Putting borders at 100°C and interior at 0°C) ============================
  static inline void init_grids(double *u, double *u_new, int N, int local_N, int rank, int size){
    int local_rows=local_N+2;
    int total_N=N+2;
  
    #ifdef _OPENMP
      #pragma omp parallel for schedule(static)
    #endif
    for(int i=0;i<local_rows;i++){
      for(int j=0;j<total_N;j++){
        if((rank==0 && i==0) || (rank==size-1 && i==local_rows-1) || (j==0) || (j==total_N-1)){
          u[INDEX(i,j,N)]=DEFAULT_BOUNDARY_TEMP;//Borders at 100°C
          u_new[INDEX(i,j,N)]=DEFAULT_BOUNDARY_TEMP;
        }else{
          u[INDEX(i,j,N)]=0.0;// Other cells are put to 0
          u_new[INDEX(i,j,N)]=0.0;
        }
      }
    }
  }
  
  // ================= Jacobi Row Update ============================
  static inline double update_rows(const double *restrict u, double *restrict u_new, int N, int start_row, int end_row){
    double max_diff=0.0;
    for(int i=start_row;i<=end_row;i++){
      #ifdef _OPENMP
        #pragma omp simd reduction(max:max_diff)
      #endif
      for(int j=1;j<=N;j++){
        u_new[INDEX(i,j,N)]=0.25*(u[INDEX(i-1,j,N)]+u[INDEX(i+1,j,N)]+
                                  u[INDEX(i,j-1,N)]+u[INDEX(i,j+1,N)]);
  
        // Determine the maximum error to be compared outside the cycle with the tolerance
        double delta=fabs(u_new[INDEX(i,j,N)]-u[INDEX(i,j,N)]);
        if(delta>max_diff){
          max_diff=delta;
        }
      }
    }
    return max_diff;
  }
  
  
#endif