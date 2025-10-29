clear;
close all;

%y=A*x+n;
%y  T*1
%A  T*N
%x  N*1
%n  T*1

T=40;
N=70;
K=5;
SNR=20;
Pow=sqrt((   10.^(SNR/10)   )/2);    
maxiter=100;


A=(randn(T,N)+ 1i*randn(T,N));

  %column normalize
 for n=1:N
     A(:,n)=A(:,n)/norm(A(:,n));
 end



x=zeros(N,1);
x_supp= randperm(N,K);
x(x_supp)=1/sqrt(2)*( randn(K,1)+ 1i*randn(K,1));
n=1/sqrt(2)*( randn(T,1)+ 1i*randn(T,1));
x=Pow*x;
Y=A*x+ n;

P=ones(N,1)/100;  %stands for the possobility of non-zeros. 
for ii=1:K
    p1=rand(1)/2+0.5; 
    P(x_supp(ii),:)= [p1];
end
%P=K/N*ones(N,1);

%%%%%%%%%%%%%%%%  initializations
alpha_star=ones(N,1)/10;   
alpha0=1;     %noise presion
diag_inv=diag(1./alpha_star);
%diag_inv=eye(N);
Phi_delta = A * diag_inv;
V_temp= 1/alpha0*eye(T) + Phi_delta * A';
Sigma = diag_inv -Phi_delta' * (V_temp \Phi_delta);
mu = alpha0 * Sigma * A' * Y;   
% mu=ones(N,1)/100;
% Sigma=eye(N);


%%%%%%%%%%%%%%% VBI algorithm
Z(:,1)=P;Z(:,2)=1-P;
[Z,alpha_star,mu, Sigma]=VBI_algorithm(Y,A,Z, maxiter,alpha_star, mu, Sigma);

NMSE_bp_mea = 20*log10(norm(abs(x- mu),'fro')/norm(abs(x),'fro'))
