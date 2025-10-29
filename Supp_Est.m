function [ pi_in ] = Supp_Est( rhat, rvar,theta,phi)
%Supp_Est 此处显示有关此函数的摘要
%   此处显示详细说明
%Formula (13) with lambda = 0.5 in Expectation-Maximization Bernoulli-Gaussian Approximate Message
%Passing by Jeremy Vila 
%coded by Chen Lei

%VsTm_fnm: probability for ST=1, dimension: NM


%lambda = parSig.lambda;%Sparsity
%theta = parSig.theta;%Mean of the Gaussian distribution
%phi = parSig.phi;%Variance of the Gaussian distribution
%S = parSig.S;%size of the vector

tmpVar = rvar + phi;
pi_in=1./(rvar./tmpVar.*exp(-(abs(rhat - theta).^2 ./tmpVar)+abs(rhat).^2 ./rvar));
%pi_out = sqrt(tmpVar./rvar) .* exp(0.5 * ((rhat - theta).^2 ./tmpVar -
%rhat.^2 ./rvar )); Real Case



pi_in = 1./ (1 + pi_in);


end

