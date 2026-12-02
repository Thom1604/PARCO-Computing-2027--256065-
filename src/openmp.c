#include "heat.h"

int main(int argc, char **argv){
  //================= Getting simulation value =================
  const SimParameters p=cli(argc,argv);

  //================= Getting the number of elements and the number of rows (the same as columns) =================
  int total_N=p.N+2; // For practical reason we need to have a predefined border around the dimension (1 left 1 right)
  size_t num_elements=(size_t)total_N*total_N;
  double mem_size_mb=(double)(num_elements*sizeof(double)*2)/(1024.0*1024.0); // Calculation Memory Needed

  //================= Print Simulation Start Banner =================
  print_banner(&p,1,mem_size_mb);

  //================= Dynamic memory allocation =================
  double *u=(double *)malloc(num_elements * sizeof(double));
  double *u_new=(double *)malloc(num_elements * sizeof(double));

  if(!u||!u_new) {
    fprintf(stderr,"[!] Memory allocation error\n");
    free(u);
    free(u_new);
    return 1;
  }

  fprintf(stdout,"[*] Numeric calculation in progress...\n");
  fflush(stdout);

  //================= The Algorithm ============================
  for(int run=0;run<p.warm_up+p.reps;run++) {

    //================= Initialisation (First-Touch: borders at 100°C, interior at 0°C) ============================
    init_grids(u,u_new,p.N,p.N,0,1);

    double start_time=0.0;
    double elapsed_time=0.0;
    double max_diff=0.0;
    double iter_max_diff=0.0;
    int iters=0;
    int converged=0; 
        
    #pragma omp parallel
    {
      #pragma omp barrier
      #pragma omp single
      start_time=now_sec();
    
      for (int k = iters; k < p.max_iters; k++) {
        #pragma omp single nowait
        max_diff = 0.0;
  
        #pragma omp for schedule(static) reduction(max:iter_max_diff)
        for(int i=1; i<=p.N;i++) {
          double row_max=update_rows(u,u_new,p.N,i,i);
          if (row_max>iter_max_diff){
            iter_max_diff=row_max;
          }
        }
  
        #pragma omp single
        {
          // Pointer changing
          double *temp=u;
          u=u_new;
          u_new=temp;
          iters=k+1;
          
          // Saving the current iteration max_diff and reset accumulator for next iteration
          max_diff = iter_max_diff;
          iter_max_diff = 0.0;
          
          // Verify the convergence (if the value is under tolerance it means that the system converges)
          if (max_diff<p.tol) {
            converged=1;
            }
        }
        if (converged){
          break;
        }
      }
      
      // Calculation time of execution of the algorithm
      #pragma omp barrier 
      #pragma omp single
      elapsed_time = now_sec()-start_time;
    }
    

    if (run>=p.warm_up) {
      // Performance values
      fprintf(stdout, "Status: %s | Max diff: %.2e | Iters: %d | Time: %.6f s\n",converged?"CONVERGED":"NOT_CONVERGED",max_diff,iters,elapsed_time);
    }
  }

  fprintf(stdout, " [*] Numeric calculation finished...\n");
  fflush(stdout);

  // Deallocation
  free(u);
  free(u_new);

  return 0;
}