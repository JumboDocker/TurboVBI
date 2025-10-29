function [ A ] = senMat_Gen( M, N, typeMat )
%senMat_Gen 此处显示有关此函数的摘要
%   此处显示详细说明

switch typeMat
    %iid Gaussian Sensing Matrix
    case 'GaussM'
        A = randn(M,N)/sqrt(M);
    case 'GaussN'
        A = randn(M,N)/sqrt(N);
    case 'CGauss'
        A = (randn(M,N) + 1i*randn(M,N)) / sqrt(2*M);
        for n=1:N
            A(:,n)=A(:,n)/norm(A(:,n));
        end
    %partical DCT Sensing Matrix
    case 'pDCT'
        perm = randperm(N);
        index_sel = perm(1:M);
        F = dctmtx(N);
        A = F(index_sel, :);
        
    %partical DFT Sensing Matrix
    case 'pDFT'
        perm = randperm(N);
        index_sel = perm(1:M);
        F = dftmtx(N)/sqrt(N);
        A = F(index_sel, :);
        
    %partical double DCT Sensing Matrix
    case 'pdouDCT'
        d = random('Binomial',1,0.5,N,1);
        d = 2 * d - 1;
        F = dctmtx(N);
        F = F' * diag(d) * F;
        perm = randperm(N);
        index_sel = perm(1:M);
        A = F(index_sel, :);
        
    %partical double DFT Sensing Matrix
    case 'pdouDFT'
        d = random('Binomial',1,0.5,N,1);
        d = 2 * d - 1;
        F = dftmtx(N)/sqrt(N);
        F = F' * diag(d) * F;
        perm = randperm(N);
        index_sel = perm(1:M);
        A = F(index_sel, :);
    case 'pDFT-RP'
        perm = randperm(N);
        index_sel = perm(1:M);
        I=eye(N);
        P=I(randperm(N),:);
        F = dftmtx(N)/sqrt(N)*P;
        A = F(index_sel, :);
        
        
end


end

