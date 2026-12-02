#include "heat.h"

int main(int argc, char **argv){
  //================= Getting simulation value =================
  const SimParameters p=cli(argc,argv);
  
  //================= Getting the  number of elements and the number of rows (the same as coloums) =================
  int total_N=p.N+2; // For practical reason we need to have a predefined border around the dimension (1 left 1 right) 
  size_t num_elements=(size_t)total_N*total_N;
  double mem_size_mb=(double)(num_elements*sizeof(double)*2)/(1024.0*1024.0); // Calulation Memory Needed

  //================= Print Simulation Start Banner =================
  print_banner(&p,1,mem_size_mb);
  
  //================= Dynamic memory allocation ================= 
  double *u=(double *) malloc(num_elements*sizeof(double)); //Also with calloc i put all value of the matrix to 0.
  double *u_new=(double *) malloc(num_elements*sizeof(double));
  
  if(!u || !u_new){
    fprintf(stderr,"Memory allocation error\n");
    free(u);
    free(u_new);
    return 1;
  }
  
  fprintf(stdout, "Numeric calculation in progress...\n");
  fflush(stdout);
  
  //================= The Algoritm ============================
  for(int run=0;run<p.warm_up+p.reps;run++){
  
    //================= Initialisation (Putting borders at 100°C and interior at 0°C) ============================
    init_grids(u,u_new,p.N,p.N,0,1);

    double start_time = now_sec();
    double max_diff=0.0;
    int iters=0;
    int converged=0; // Variabile to track convergence status
  
    for(iters=0;iters<p.max_iters;iters++){
      max_diff=update_rows(u,u_new,p.N,1,p.N);

      // Pointer changing 
      double *temp=u;
      u=u_new;
      u_new=temp;
      
      // Verify the convergence (if the value is under a tolerance it means that the system converges) 
      if(max_diff<p.tol){
        iters++; //I increment to get the last value update
        converged=1;
        break;
      }
    }

    // Calculation time of execution of the algoritm
    double elapsed_time=now_sec()-start_time;
    
    if(run>=p.warm_up){
      // Performance values
      fprintf(stdout, "Status: %s | Max diff: %.2e | Iters: %d | Time: %.6f s\n",converged?"CONVERGED":"NOT_CONVERGED",max_diff,iters,elapsed_time);
    }
  } 
  
  fprintf(stdout, "Numeric calculation finished...\n");
  fflush(stdout);
  
  //Deallocation
  free(u);
  free(u_new);
  
  return 0;
}