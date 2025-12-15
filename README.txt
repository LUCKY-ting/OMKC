
MATLAB Code for the paper: Optimal Multi-Kernel Combination for Online Multi-Label Classification£¨submitted to Neurocomputing journal£©

## guideline for how to use this code £¨requiring matlab r2016b or higher version£©

1. "draw_onlineLoss_c_RFF_PolynomialKernels.m" is a demo for our proposed OMKC and the compared algorithms used in our eperiments, where Polynomial Kernels are used. 
2. "draw_onlineLoss_c_RFF_LaplaceKernels.m" is a demo for our proposed OMKC and the compared algorithms used in our eperiments, where Laplacian Kernels are used. 

3. "draw_onlineLoss_c_RFF_PolynomialKernels.m" and "draw_onlineLoss_c_RFF_LaplaceKernels.m" rely on the following C files to run:
    "OMKC_fixedThreshold_draw.c"
    "OKS_OMC_RFF_fixedThreshold_draw.c"
    "OMKC_adaptiveThreshold_draw.c"
    "OKS_OMC_RFF_adaptiveThreshold_draw.c"
    "FFLT_RFF.c"
    "PAML_I_RFF.c"
    You should first input 
    "mex  OMKC_fixedThreshold_draw.c" 
    "mex  OKS_OMC_RFF_fixedThreshold_draw.c" 
    "mex  OMKC_adaptiveThreshold_draw.c" 
    "mex  OKS_OMC_RFF_adaptiveThreshold_draw.c" 
    "mex  FFLT_RFF.c"
    "mex  PAML_I_RFF.c"
    in the command window of matlab in order to build executable mex-files, then run .m file.


ATTN: 
- This package is free for academic usage. You can run it at your own risk. For other purposes, please contact Tingting ZHAI (zhtt@yzu.edu.cn).
- This package was developed by Tingting ZHAI (zhtt@yzu.edu.cn). For any problem concerning the code, please feel free to contact Mrs.ZHAI.
