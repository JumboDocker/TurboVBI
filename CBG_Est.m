function [ xhat, xvar ] = CBG_Est( rhat, rvar,  phi,theta,lambda)
%CBG_Est 此处显示有关此函数的摘要
%   此处显示详细说明

%lambda = parSig.lambda;%Sparsity
%theta = parSig.theta;%Mean of the Gaussian distribution
%phi = parSig.phi;%Variance of the Gaussian distribution
%N = parSig.N;%size of the vector

%lambda = min(1-1e-11, max(1e-11, lambda));
alpha = -abs(rhat - theta).^2 ./ (phi + rvar) + abs(rhat).^2 ./ rvar;
% alpha(alpha > 50) = 50;
% alpha(alpha < -50) = -50;
%beta = lambda./(1-lambda) .* sqrt(rvar./(phi + rvar)) .* exp(0.5 * alpha);
beta = lambda./(1-lambda) .* (rvar./(phi + rvar)) .* exp(alpha);%0.5* is removed for complex estiamtion
%beta = min(1e100, max(1e-100, beta))
pii = 1./(1 + 1./beta);
gamma = (rhat./rvar + theta./phi) ./ (1./rvar + 1./phi);
nu = 1./(1./rvar + 1./phi);

xhat = pii.*gamma;
xvar = pii.*(nu + abs(gamma).^2) - pii.^2 .* abs(gamma).^2;


end

