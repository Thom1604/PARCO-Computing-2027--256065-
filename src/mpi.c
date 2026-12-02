#define _MPI
#include "heat.h"

int main(int argc, char **argv){
  //================= MPI Inizialisation =================
  MPI_Init(&argc, &argv);
  int rank=0,size=0;
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  MPI_Comm_size(MPI_COMM_WORLD,&size);

  //================= Getting simulation value =================
  const SimParameters p=cli(argc,argv);
  
  
  //================= Getting the  number of elements and the number of rows (the same as coloums) =================
  int total_N=p.N+2; // For practical reason we need to have a predefined border around the dimension (1 left 1 right)
  int local_N=(p.N/size)+(rank<(p.N%size)?1:0); 
  int local_rows=local_N+2; 
  size_t num_elements=(size_t)local_rows*total_N;
  double mem_size_mb=(double)(num_elements*sizeof(double)*2*size)/(1024.0*1024.0); // Calulation Memory Needed

  //================= Print Simulation Start Banner =================
  if(rank==0){
    print_banner(&p,size,mem_size_mb);
  }
    
  //================= Dynamic memory allocation ================= 
  double *u=(double *) calloc(num_elements,sizeof(double)); //Also with calloc i put all value of the matrix to 0.
  double *u_new=(double *) calloc(num_elements,sizeof(double));
  
  if(!u || !u_new){
    fprintf(stderr," [!] Memory allocation error\n");
    free(u);
    free(u_new);
    MPI_Abort(MPI_COMM_WORLD,1);
    return 1;
  }
  
  // Neighbour control , I assign if there is a neighbour or if I'm on the edges (Halo exchange)
  int top_neighbor=(rank>0)?(rank-1):MPI_PROC_NULL;
  int bottom_neighbor=(rank<size-1)?(rank+1):MPI_PROC_NULL;
  if(rank==0){
    fprintf(stdout, "[*] Numeric calculation in progress... \n");
    fflush(stdout);
  }
    
  // Algoritm
  for(int run=0;run<p.warm_up+p.reps;run++){
    //================= Initialisation (Putting borders at the Default Temperature of 100°C )============================
    init_grids(u,u_new,p.N,local_N,rank,size);
  
    MPI_Barrier(MPI_COMM_WORLD); // To synchronize all the process before the execution
    double start_time=now_sec();
    double max_diff=0.0;
    int iters=0;
    int converged=0;
  
    for(iters=0;iters<p.max_iters;iters++){
      
      MPI_Request reqs[4];
      
      // I get the values of the cell up and down of the calculated cell & I send the values to the top and bottom cell for calculation
      MPI_Irecv(&u[INDEX(local_N+1,0,p.N)],p.N+2,MPI_DOUBLE,bottom_neighbor,0,MPI_COMM_WORLD,&reqs[0]);
      MPI_Irecv(&u[INDEX(0,0,p.N)],p.N+2,MPI_DOUBLE,top_neighbor,1,MPI_COMM_WORLD,&reqs[1]);
      
      MPI_Isend(&u[INDEX(1,0,p.N)],p.N+2,MPI_DOUBLE,top_neighbor,0,MPI_COMM_WORLD,&reqs[2]);
      MPI_Isend(&u[INDEX(local_N,0,p.N)],p.N+2,MPI_DOUBLE,bottom_neighbor,1,MPI_COMM_WORLD,&reqs[3]);
      
      // Calculation of the average of the 4 near neighbours (interior rows independent from halo)
      double local_max_diff = 0.0;
      if(local_N>2){
        local_max_diff=update_rows(u,u_new,p.N,2,local_N-1);
      }
      
      MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

      // Calculation of top and bottom border rows after halo exchange completes
      if(local_N>=1){
        double diff_top=update_rows(u,u_new,p.N,1,1);
        if(diff_top>local_max_diff){
          local_max_diff=diff_top;
        }
      }
      if(local_N>=2){
        double diff_bot=update_rows(u,u_new,p.N,local_N,local_N);
        if(diff_bot>local_max_diff){
          local_max_diff=diff_bot;
        }
      }
      
      // Global maximum error reduction across all processes
      MPI_Allreduce(&local_max_diff,&max_diff,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  
      // Pointer changing 
      double *temp=u;
      u=u_new;
      u_new=temp;
      
      // Verify the convergence (if the value is under a tolerance it means that the system converges) Ma 
      if(max_diff<p.tol){
        iters++; //I increment to get the last value update
        converged=1;
        break;
      }
    }
    
    // Calculation time of execution of the algoritm
    MPI_Barrier(MPI_COMM_WORLD);
    double elapsed_time = now_sec() - start_time;
    if(run>=p.warm_up){  
      if (rank == 0) {
        fprintf(stdout, "Status: %s | Max diff: %.2e | Iters: %d | Time: %.6f s\n",converged?"CONVERGED":"NOT_CONVERGED",max_diff,iters,elapsed_time);
      }
    }
  }
  if(rank==0){
    fprintf(stdout, "Numeric calculation finished...\n");
    fflush(stdout);
  }
  
  //Deallocation
  free(u);
  free(u_new);
  
  //MPI end of usage
  MPI_Finalize();
  
  return 0;
}