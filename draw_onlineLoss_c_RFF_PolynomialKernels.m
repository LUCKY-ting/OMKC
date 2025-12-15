clc
clear
addpath  ../cauchy/
addpath ../laplace/
addpath ../SRF-master/
addpath(genpath('../SRF-master/minFunc_2012'));

dname = 'medical';
% load(['../datasets/' dname '.mat']);
load(['../datasets/' dname '-train.mat']);
load(['../datasets/' dname  '-test.mat']);
data = [trainData; testData];
labels = [trainLabel; testLabel];
clear trainData testData trainLabel testLabel

[n, d] = size(data);
L = size(labels, 2);

%%running settings for OKS-OMC 
epoch = 1;
times = 20;
maxIter = L;
initNum = round(n*0.05);

%%hyperparameters for multi-kernel models
lambda = 10^(-6);
eta = 2^(-2);
beta = 0.25;
gamma = 0;
%%hyperparameters for single-kernel models
optKerID_f = 7; % the optimal kernel id for the single-kernel algorithm FFLT
optKerID_p = 7; % the optimal kernel id for the single-kernel algorithm PAML-I
C = 2^(-5);


D = round(4*d);%  # random RFF components
tname = [upper(dname(1)), dname(2:end) ' ($D = 4d$)'];
sname =  [upper(dname(1)), dname(2:end) '(D=4d)'];

%%hyperparameters for generating random fourier features
order = [1 2 3 4 5 6 7];    %Polynominal kernel hyperparameter

P = size(order,2);  % the size of the predefined Polynominal kernel set

transformedData = zeros(2*D*P,n);

%% setting for parallel pool according to your PC specifications
pp = gcp('nocreate');
nw = 10;
if isempty(pp)
    parpool(nw); %creates and returns a parallel pool with the specified number of workers.
else
    if pp.NumWorkers ~= nw
        delete(pp);
        parpool(nw);
    end
end

%% for the reproducibility of experimental results
sr = RandStream.create('mt19937ar','Seed',1);
RandStream.setGlobalStream(sr);

%% generating random fourier features
tStart = tic;
%% L2-normalized input data before using polynomial kernels 
normsX = sqrt(sum(data.^2,2));
data = data ./ normsX;
data(isnan(data))= 0; 
%% calculating the explicit feature mappings for polynomial kernels 
for p = 1: P
    transformedData(2*D*(p-1)+1:2*D*p,:) = gen_RFF(data, 2, order(p), 10, D);
end
clear data W b normsX
generateFeaturesTime = toc(tStart);

%% for storing the performance metrics' values
metrics1 = zeros(times,10);
metrics2 = zeros(times,10);
metrics3 = zeros(times,10);
metrics4 = zeros(times,10);
metrics5 = zeros(times,10);
metrics6 = zeros(times,10);
output_miu1 = zeros(times,P);
output_miu2 = zeros(times,P);
output_miu3 = zeros(times,P);
output_miu4 = zeros(times,P);
costTime1 = zeros(1, times);
costTime2 = zeros(1, times);
costTime3 = zeros(1, times);
costTime4 = zeros(1, times);
costTime5 = zeros(1, times);
costTime6 = zeros(1, times);
avg_loss1 = zeros(n, times);
avg_loss2 = zeros(n, times);
labels = labels';
allPerms = cell(1, times);
for run = 1:times
    allPerms{run} = randperm(n);
end

singleKerData1 = transformedData(2*D*(optKerID_f-1)+1:2*D*optKerID_f,:);
singleKerData2 = transformedData(2*D*(optKerID_p-1)+1:2*D*optKerID_p,:);

parfor run = 1:times
    index = allPerms{run};
    tStart1 = tic;
    [~, ~, output_miu1(run,:), ~, metrics1(run,:),avg_loss1(:,run)] = OMKC_fixedThreshold_draw(transformedData,labels, index, initNum, 2*D, P, lambda, eta, beta, maxIter, gamma);
    costTime1(run) = toc(tStart1);
    tStart2 = tic;
    [~, ~, output_miu2(run,:), ~, ~,avg_loss2(:,run)] = OKS_OMC_RFF_fixedThreshold_draw(transformedData,labels, index, initNum, 2*D, P, lambda, eta, beta, maxIter, gamma);
    costTime2(run) = toc(tStart2);
    
    tStart3 = tic;
    [~, ~, output_miu3(run,:), ~, metrics3(run,:)] = OMKC_adaptiveThreshold_draw(transformedData,labels, index, initNum, 2*D, P, lambda, eta, beta, maxIter);
    costTime3(run) = toc(tStart3);
    tStart4 = tic;
    [~, ~, output_miu4(run,:), ~, metrics4(run,:)] = OKS_OMC_RFF_adaptiveThreshold_draw(transformedData,labels, index, initNum, 2*D, P, lambda, eta, beta, maxIter);
    costTime4(run) = toc(tStart4);
    
    tStart5 = tic;
    [ ~, metrics5(run,:)] = FFLT_RFF(singleKerData1,labels, index, 1, eta, maxIter, initNum, gamma);
    costTime5(run) = toc(tStart5);
    tStart6 = tic;
    [ ~, metrics6(run,:)] = PAML_I_RFF(singleKerData2,labels, index, C, initNum);
    costTime6(run) = toc(tStart6);

end


mean_loss1 = mean(avg_loss1,2);
mean_loss2 = mean(avg_loss2,2);
  
total = size(mean_loss1,1);
interval = floor(total/30); %the interval of online rounds

figure; hold on; box on; grid on;
plot(interval:interval:total, mean_loss1(interval:interval:total),'-x','LineWidth',1.5,'markersize',6, 'Color',[1 0 1]);
plot(interval:interval:total, mean_loss2(interval:interval:total),'-ro','LineWidth',1.5,'markersize',6);
title(tname,'Interpreter', 'latex');
set(gca,'FontSize',16,'fontname','Times New Roman');
xlabel('Round number','fontsize',18,'fontname','Times New Roman');
ylabel('Averaged cumulative loss','fontsize',18,'fontname','Times New Roman');
legend('OMKC','OKS-OMC','Location','northeast');
set(gcf, 'PaperPosition', [0 0.1 14.8167 11.1125]);%设置图的位置, 图片左下角的坐标（pdf页面左下角为（0，0）），图片的宽高
set(gcf, 'PaperSize', [14 11.3]); %设置pdf纸张的大小，分别表示pdf页面的长宽
saveas(gcf, ['figs/' sname '.pdf']);
    

% %%------------------------output result to file-------------------------------------------------
fid = fopen('CompareResults.csv','a');
fprintf(fid,'generateFeaturesTime [s], %.4f\n ',generateFeaturesTime);
fprintf(fid,[dname ': OMKC \n']);
fprintf(fid,'runTimes, maxIter, P, initNum, D, gamma, lambda, eta, beta, precision, +std, recall, +std, F1score, +std, macro_F1score, +std, micro_F1score, +std, hammingloss, +std, subsetAccuracy, +std, rankingLoss, +std, oneErr, +std, accuracy, +std, time [s] \n ');
fprintf(fid, '%d, %d, %d, %d, %d, %f, %g, %g, %g, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f \n', ...
    times, maxIter, P, initNum, D, gamma, lambda, eta, beta, mean(metrics1(:,1)), std(metrics1(:,1)), mean(metrics1(:,2)), std(metrics1(:,2)), mean(metrics1(:,3)), std(metrics1(:,3)),...
    mean(metrics1(:,4)), std(metrics1(:,4)), mean(metrics1(:,5)), std(metrics1(:,5)), ...
    mean(metrics1(:,6)), std(metrics1(:,6)), mean(metrics1(:,7)), std(metrics1(:,7)),...
    mean(metrics1(:,8)), std(metrics1(:,8)), mean(metrics1(:,9)), std(metrics1(:,9)),mean(metrics1(:,10)), std(metrics1(:,10)), mean(costTime1));

fprintf(fid,[dname ':OMKC-adaptive \n']);
fprintf(fid,'runTimes, maxIter, P, initNum, D, gamma, lambda, eta, beta, precision, +std, recall, +std, F1score, +std, macro_F1score, +std, micro_F1score, +std, hammingloss, +std, subsetAccuracy, +std, rankingLoss, +std, oneErr, +std, accuracy, +std, time [s] \n ');
fprintf(fid, '%d, %d, %d, %d, %d, %f, %g, %g, %g, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f \n', ...
    times, maxIter, P, initNum, D, gamma, lambda, eta, beta, mean(metrics3(:,1)), std(metrics3(:,1)), mean(metrics3(:,2)), std(metrics3(:,2)), mean(metrics3(:,3)), std(metrics3(:,3)),...
    mean(metrics3(:,4)), std(metrics3(:,4)), mean(metrics3(:,5)), std(metrics3(:,5)), ...
    mean(metrics3(:,6)), std(metrics3(:,6)), mean(metrics3(:,7)), std(metrics3(:,7)),...
    mean(metrics3(:,8)), std(metrics3(:,8)), mean(metrics3(:,9)), std(metrics3(:,9)),mean(metrics3(:,10)), std(metrics3(:,10)), mean(costTime3));

fprintf(fid,[dname ':OKS-OMC-adaptive \n']);
fprintf(fid,'runTimes, maxIter, P, initNum, D, gamma, lambda, eta, beta, precision, +std, recall, +std, F1score, +std, macro_F1score, +std, micro_F1score, +std, hammingloss, +std, subsetAccuracy, +std, rankingLoss, +std, oneErr, +std, accuracy, +std, time [s] \n ');
fprintf(fid, '%d, %d, %d, %d, %d, %f, %g, %g, %g, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f \n', ...
    times, maxIter, P, initNum, D, gamma, lambda, eta, beta, mean(metrics4(:,1)), std(metrics4(:,1)), mean(metrics4(:,2)), std(metrics4(:,2)), mean(metrics4(:,3)), std(metrics4(:,3)),...
    mean(metrics4(:,4)), std(metrics4(:,4)), mean(metrics4(:,5)), std(metrics4(:,5)), ...
    mean(metrics4(:,6)), std(metrics4(:,6)), mean(metrics4(:,7)), std(metrics4(:,7)),...
    mean(metrics4(:,8)), std(metrics4(:,8)), mean(metrics4(:,9)), std(metrics4(:,9)),mean(metrics4(:,10)), std(metrics4(:,10)), mean(costTime4));


fprintf(fid,[dname ':FFLT_RFF \n']);
fprintf(fid,'runTimes, maxIter, optiPloyKernel, initNum, D, gamma, eta, eta,eta, precision, +std, recall, +std, F1score, +std, macro_F1score, +std, micro_F1score, +std, hammingloss, +std, subsetAccuracy, +std, rankingLoss, +std, oneErr, +std, accuracy, +std, time [s] \n ');
fprintf(fid, '%d, %d, %d, %d, %d, %f, %f, %f, %f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f \n', ...
    times, maxIter, order(optKerID_f), initNum, D, gamma, eta, eta, eta, mean(metrics5(:,1)), std(metrics5(:,1)), mean(metrics5(:,2)), std(metrics5(:,2)), mean(metrics5(:,3)), std(metrics5(:,3)),...
    mean(metrics5(:,4)), std(metrics5(:,4)), mean(metrics5(:,5)), std(metrics5(:,5)), ...
    mean(metrics5(:,6)), std(metrics5(:,6)), mean(metrics5(:,7)), std(metrics5(:,7)),...
    mean(metrics5(:,8)), std(metrics5(:,8)), mean(metrics5(:,9)), std(metrics5(:,9)),mean(metrics5(:,10)), std(metrics5(:,10)), mean(costTime5));

fprintf(fid,[dname ':PAML_I_RFF \n']);
fprintf(fid,'runTimes, maxIter, optiPloyKernel, initNum, D, C, C, C, C, precision, +std, recall, +std, F1score, +std, macro_F1score, +std, micro_F1score, +std, hammingloss, +std, subsetAccuracy, +std, rankingLoss, +std, oneErr, +std, accuracy, +std, time [s] \n ');
fprintf(fid, '%d, %d, %d, %d, %d, %f, %f, %f, %f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f \n', ...
    times, maxIter, order(optKerID_p), initNum, D, C, C, C, C, mean(metrics6(:,1)), std(metrics6(:,1)), mean(metrics6(:,2)), std(metrics6(:,2)), mean(metrics6(:,3)), std(metrics6(:,3)),...
    mean(metrics6(:,4)), std(metrics6(:,4)), mean(metrics6(:,5)), std(metrics6(:,5)), ...
    mean(metrics6(:,6)), std(metrics6(:,6)), mean(metrics6(:,7)), std(metrics6(:,7)),...
    mean(metrics6(:,8)), std(metrics6(:,8)), mean(metrics6(:,9)), std(metrics6(:,9)),mean(metrics6(:,10)), std(metrics6(:,10)), mean(costTime6));
fclose(fid);




