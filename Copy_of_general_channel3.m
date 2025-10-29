K=6;N=32;
phi=1; theta=0;
lambda=K/N;
cor=0.05;
rho01=cor*lambda;
rho10=(1-lambda)*rho01/lambda;
[x SR]=MC_BG_Gen_SU(N,K,phi,theta,rho10,rho01);
IDX = find(abs(x)>0.1);
suplength = size(IDX,1);
x2 = zeros(N,1);
x2(IDX(1:suplength-1)) = 1/sqrt(2)*(randn(suplength-1,1)+1j*randn(suplength-1,1));
idxvec = 1:1:N;
idxvec(IDX)=[];
% idx2 = idxvec(randperm(N-K,1));
idx2 = min(IDX)-1;
x2(idx2) = 1/sqrt(2)*(randn(1,1)+1j*randn(1,1));




save('x','x');
save('x2','x2');

 
 