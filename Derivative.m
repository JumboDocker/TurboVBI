
function F = Derivative( rhat, rvar, phi,theta,lambda)
% lambda = parSig.lambda;%Sparsity
% theta = parSig.theta;%Mean of the Gaussian distribution
% phi = parSig.phi;%Variance of the Gaussian distribution


alpha = -abs(rhat - theta).^2 ./ (phi + rvar) + abs(rhat).^2 ./ rvar;
beta = lambda./(1-lambda) .* (rvar./(phi + rvar)) .* exp(alpha);%0.5* is removed for complex estiamtion
pii = 1./(1 + 1./beta);
gamma = (rhat./rvar + theta./phi) ./ (1./rvar + 1./phi);

F=pii.*1./rvar./ (1./rvar + 1./phi)+pii.*abs(gamma).^2./rvar./(beta + 1);
%F=pii.*1./rvar./ (1./rvar + 1./phi)+2*gamma.*gamma./rvar./(beta.*(1 + 1./beta).^2);



end