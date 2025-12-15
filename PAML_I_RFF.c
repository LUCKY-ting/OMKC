#include "mex.h"
#include "math.h"
#include "matrix.h"
#include "stdlib.h"
#include "float.h"
#include "time.h"


#define Malloc(type,n) (type *)malloc((n)*sizeof(type))

double maxfun(double a, double b)
{
    if (a >= b) return a;
    else return b;
}

double minfun(double a, double b)
{
    if (a <= b) return a;
    else return b;
}

double uniform(double a, double b)
{
    return ((double) rand())/ RAND_MAX * (b -a) + a;
}

int binornd(double p)
{
    int x;
    double u;
    u = uniform(0.0, 1.0);
    x = (u <= p)? 1:0;
    return(x);
}


int getRandInt(int lowerLimit, int upperLimit){ // get an randomized interger in [lowerLimit, upperLimit]
    return lowerLimit + rand() % (upperLimit - lowerLimit + 1);
}

void randPerm(double *index, int N){
    int i, r1, r2, tmp;
    for(i=0; i < N; i++){
        r1 = getRandInt(0, N-1);
        r2 = getRandInt(0, N-1);
        if (r1!=r2){
            tmp =  index[r1];
            index[r1]= index[r2];
            index[r2] = tmp;
        }
    }
}

double squareNorm(double *x, int len){
    int i;
    double sum = 0;
    for(i = 0;i < len; i++){
        sum = sum + x[i] * x[i];
    }
    return sum;
}

void mexFunction(int nlhs, mxArray *plhs[],
        int nrhs, const mxArray *prhs[])
{
    if(nrhs != 5) {
        mexErrMsgIdAndTxt("MyToolbox:arrayProduct:nrhs",
                "5 inputs required.");
    }
    // if(mxIsSparse(prhs[0])==0 || mxIsSparse(prhs[1])==0){
    //     mexErrMsgIdAndTxt("MyToolbox:arrayProduct:nrhs",
    //             "data or label matrix is not sparse!");
    // }
    
    
    double *data, *labels, *w, *metrics, *index, *x, *y, C, minV, maxV, f_t_1, f_t_2, alpha, beta, snx;
    int i,j,k,p,q,N,d,L,low,high,nonzerosNum,low1,high1,r_t,s_t,maxIterNum,iter;
//     mwIndex *ir, *jc, *ir1, *jc1;
    int * idx, maxId, t, Y_t_size, n_Y_t_size, start;
    double pred_count, true_count,union_count, diffNum, misorder, maxPred_v, sum_tp, sum_fp, sum_fn, this_F;
    
    /*Read Input Data*/
    data = mxGetPr(prhs[0]);  // use the mxGetPr function to point to the input matrix data.
    labels = mxGetPr(prhs[1]);
    index = mxGetPr(prhs[2]);
    C = mxGetScalar(prhs[3]);
    start = mxGetScalar(prhs[4]);
    
    // a column is an instance
    d = (int)mxGetM(prhs[0]); //get Number of rows in array
    N = (int)mxGetN(prhs[0]); //get Number of columns in array
    L = (int)mxGetM(prhs[1]); //the dimension of each label vector

    
    /* preparing outputs */
    plhs[0] = mxCreateDoubleMatrix(d, L+1, mxREAL);
    w = mxGetPr(plhs[0]);
    //store metric values: precision,recall,F1,macro_F1_score,micro_F1_score,hammingLoss,subsetAccuracy,rankingLoss,oneError
    plhs[1] = mxCreateDoubleMatrix(1, 10, mxREAL);
    metrics = mxGetPr(plhs[1]);
    
    double *pred_v = Malloc(double,L+1);
    double *pred_y = Malloc(double,L);  //store the predicted result
    double *tp = Malloc(double,L);
    double *fp = Malloc(double,L);
    double *fn = Malloc(double,L);
    for (k = 0; k < L; k++){
        tp[k] = 0;
        fp[k] = 0;
        fn[k] = 0;
    }
    srand(0);
    
    /* start loop */
    for(i = 0; i < N; i++)
    {
        j = index[i] - 1;
        // get each instance
        low = j*d; high = (j+1)*d;
        x = Malloc(double,d); // 
        for (k = low; k < high; k++){
            x[k-low] = data[k];
        }
        
       // get each label vector
        y = Malloc(double,L);
        Y_t_size = 0;
        low1 = j*L; high1 = (j+1)*L;
        for (k = low1; k < high1; k++){
            y[k-low1] = labels[k];
            if (y[k-low1] == 1)
                Y_t_size++; // record the number of relevant labels
        }
        n_Y_t_size = L - Y_t_size; // the number of irrelevant labels
        
        // get predicted value for each label
        for (k = 0; k <= L; k++){
            pred_v[k] = 0;
            for (p = 0; p < d; p++){
                pred_v[k] += w[k*d + p] * x[p];
            }
        }
        
        //---------------- update Online Metrics----------------------
        if (i + 1 > start){
            pred_count = 0;
            true_count = 0;
            union_count = 0;
            maxPred_v = -DBL_MAX;
            maxId = -1;
            for (k = 0; k < L; k++){
                if (pred_v[k] > pred_v[L]){
                    pred_y[k] = 1;
                    pred_count = pred_count + 1;
                    true_count = true_count + pred_y[k]*y[k];
                }else
                    pred_y[k] = 0;
                
                if (pred_v[k] > maxPred_v){
                    maxPred_v = pred_v[k];
                    maxId = k;
                }
                if (pred_y[k] == 1 || y[k] == 1)
                    union_count = union_count + 1;
            }
            
            if (pred_count != 0) //update precision
                metrics[0] = metrics[0] + true_count / pred_count;
            else if (Y_t_size == 0)
                metrics[0] = metrics[0] + 1;
            
            if (Y_t_size != 0) //update recall
                metrics[1] = metrics[1] + true_count / Y_t_size;
            else if (pred_count == 0)
                metrics[1] = metrics[1] + 1;

            if (union_count != 0)   //update accuracy
                metrics[9] =  metrics[9] + true_count / union_count;
            else
                metrics[9] =  metrics[9] + 1;
            
            diffNum = 0;
            int *releIdx = Malloc(int,Y_t_size);
            int *irreIdx = Malloc(int,n_Y_t_size);
            int rc = 0,irc = 0;
            for (k = 0; k < L; k++){  //update for macroF1 and microF1
                if (y[k] == 1 &&  pred_y[k] == 1)
                    tp[k] = tp[k] + 1;
                else if (y[k] == 1 && pred_y[k] == 0)
                    fn[k] = fn[k] + 1;
                else if (y[k] == 0 && pred_y[k] == 1)
                    fp[k] = fp[k] + 1;
                
                if (y[k] != pred_y[k])
                    diffNum = diffNum + 1;
                
                if(y[k] == 1)
                    releIdx[rc++] = k;
                else
                    irreIdx[irc++] = k;
            }
            
            metrics[5] = metrics[5] + diffNum / L; //update hamming loss
            metrics[6] = metrics[6] + (diffNum == 0); //update subset accuracy
            
            misorder = 0;
            if(Y_t_size !=0 && n_Y_t_size !=0){ //update ranking loss and one error
                for (k = 0; k < Y_t_size; k++){
                    for (q = 0; q < n_Y_t_size; q++){
                        if (pred_v[releIdx[k]] <= pred_v[irreIdx[q]])
                            misorder = misorder + 1;
                    }
                }
                metrics[7] = metrics[7] + misorder / (Y_t_size*n_Y_t_size);
                if (y[maxId] == 0)
                    metrics[8] = metrics[8] + 1;
            }
            free(releIdx);
            free(irreIdx);
            
        }
        //%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        
        //update multi-label model
        if (Y_t_size > 0 && n_Y_t_size > 0)
            maxIterNum = Y_t_size * n_Y_t_size;
        else
            maxIterNum = L;
        
        for (iter = 0; iter < maxIterNum; iter++){
            // compute r_t and s_t
            minV = DBL_MAX;
            maxV = -DBL_MAX;
            r_t = -1;
            s_t = -1;
            for(k = 0; k < L; k++){
                if(y[k] == 1){
                    if (pred_v[k] < minV){
                        minV = pred_v[k];
                        r_t = k;
                    }
                }else{
                    if(pred_v[k] > maxV){
                        maxV = pred_v[k];
                        s_t = k;
                    }
                }
            }
            if (r_t != -1)
                f_t_1 = 1 - (pred_v[r_t] - pred_v[L]);
            else{
                f_t_1 = NAN;
                r_t = 0;
            }
            if (s_t != -1)
                f_t_2 = 1 - (pred_v[L] - pred_v[s_t]);
            else{
                f_t_2 =  NAN;
                s_t = 0;
            }
            
            snx = 1;
            // compute alpha and beta
            if (isnan(f_t_1)!= 0){
                alpha = 0;
                beta = minfun(maxfun(0, f_t_2 / (2 * snx)), C);
            }else if (isnan(f_t_2)!=0){
                alpha = minfun(maxfun(0, f_t_1 / (2 * snx)), C);
                beta = 0;
            }else if(f_t_1 <=0 && f_t_2<=0){
                alpha = 0;
                beta = 0;
            }else if(f_t_1 <= -0.5 * f_t_2 && f_t_2>0 && f_t_2 <= 2*C*snx){
                alpha = 0;
                beta = f_t_2 / (2 * snx);
            }else if(f_t_1 <= -C*snx && f_t_2 > 2*C*snx ){
                alpha = 0;
                beta = C;
            }else if(f_t_1 > -C*snx && f_t_1 <= C*snx && f_t_2 >= -0.5*f_t_1 + 3*C*snx/2){
                alpha = 0.5 * (C + f_t_1/snx);
                beta = C;
            }else if(f_t_1 > C*snx && f_t_2 > C*snx){
                alpha = C;
                beta = C;
            }else if(f_t_2 > -C*snx && f_t_2 <= C*snx && f_t_1 >= -0.5*f_t_2 + 3*C*snx/2){
                alpha = C;
                beta = 0.5 * (C + f_t_2/snx);
            }else if(f_t_2 <= -C*snx && f_t_1 > 2*C*snx){
                alpha = C;
                beta = 0;
            }else if(f_t_2 <= -0.5 * f_t_1 && f_t_1 > 0 && f_t_1 <= 2*C*snx){
                alpha = f_t_1 / (2 * snx);;
                beta = 0;
            }else{
                alpha = (2*f_t_1 + f_t_2) / (3 * snx);
                beta = (f_t_1 + 2*f_t_2) / (3 * snx);
            }
            
            if(alpha == 0 && beta == 0)  break;
            
            // update the model
            for (p = 0; p < d; p++){
                w[r_t*d + p] =  w[r_t*d + p] + alpha * x[p];
                w[s_t*d + p] =  w[s_t*d + p] - beta * x[p];
                w[L*d + p] =  w[L*d + p] - (alpha - beta) * x[p];
            }
            
            // re-compute the predicted value for label r_t, s_t, L
            pred_v[r_t] =  pred_v[r_t] + alpha;
            pred_v[s_t] =  pred_v[s_t] - beta;
            pred_v[L] =  pred_v[L] - (alpha - beta);
        }
        free(x);
        free(y);
    }
    
    t = N - start;  // the number of examples evaluated
    metrics[0] = metrics[0]/t;
    metrics[1] = metrics[1]/t;
    if (metrics[0] != 0 && metrics[1] != 0)
        metrics[2] = 2 * metrics[0] * metrics[1] / (metrics[0] + metrics[1]);
    else
        metrics[2] = 0;
    metrics[5] = metrics[5]/t;
    metrics[6] = metrics[6]/t;
    metrics[7] = metrics[7]/t;
    metrics[8] = metrics[8]/t;
    metrics[9] = metrics[9]/t;
    
    metrics[3] = 0;
    sum_tp = 0;
    sum_fp = 0;
    sum_fn = 0;
    for(k = 0; k < L; k++){
        this_F = 0;
        if (tp[k] != 0 || fp[k]!= 0 || fn[k] != 0)
            this_F = (2*tp[k]) / (2*tp[k] + fp[k] + fn[k]);
        metrics[3] = metrics[3] + this_F;
        
        sum_tp = sum_tp + tp[k];
        sum_fp = sum_fp + fp[k];
        sum_fn = sum_fn + fn[k];
    }
    metrics[3] = metrics[3] / L;
    metrics[4] = (2*sum_tp) / (2*sum_tp + sum_fp + sum_fn);
    
    free(pred_v);
    free(pred_y);
    free(tp);
    free(fp);
    free(fn);
}

