function [m,V,D,F,iter,sigma2,allm,all_scores,info] = ...
    fitVariationalLaplaceThermo_joint(y,fun,m0,S0,maxIter,tol,opts)
% Joint parameter/state Gauss-Newton/Laplace inversion with equilibrium data.
%
% Called by fitVariationalLaplaceThermo_GC when opts.equilibrium.enabled.
% fun(z) returns [prediction,aux]; aux.dx is f(x,u0,P), not the state norm.
% The callback owns the parameter/state transformations and may return
% aux.x0, aux.parameters and diagnostics. Every evaluation is deterministic
% in z; it must NOT update hidden state or perform a fixed-point search.
%
% The exact accepted energy is spectral data + equilibrium + ORIGINAL prior.
% Gradients/curvature contain all three blocks. Numerical differentiation
% reevaluates both prediction and flow. GC acts only on the spectral block.
% Fixed residual scales prevent process-noise inflation hiding equilibrium
% errors. No prior covariance smoothing or recentering is performed.
%
% Fourth output F: Laplace approximation to the augmented log evidence.
% Eighth output: accepted log-joint scores (NOT an entropy-inclusive ELBO).
% This opt-in backend is a Gaussian GN/Laplace model; the historical
% thermodynamic/noise-adaptation path is unchanged in its original file.

if nargin < 7 || isempty(opts), opts = struct; end
if nargin < 6 || isempty(tol), tol = 1e-6; end
if nargin < 5 || isempty(maxIter), maxIter = 64; end
cfg = joint_defaults(opts);
validateattributes(maxIter, {'numeric'}, {'scalar','integer','positive','finite'});
validateattributes(tol, {'numeric'}, {'scalar','positive','real','finite'});
y = real_vector(y, cfg.complexTolerance, 'Observed spectrum');
m0 = real_vector(m0, cfg.complexTolerance, 'Prior coordinate mean');
nP = numel(m0);
S0 = full(S0);
assert(isequal(size(S0),[nP nP]) && isreal(S0) && all(isfinite(S0(:))), ...
    'joint:Prior','Prior coordinate covariance must be real, finite and square.');
assert(norm(S0-S0','fro') <= 1e-10*max(norm(S0,'fro'),realmin), ...
    'joint:Prior','Prior coordinate covariance must be symmetric.');
[L,flag] = chol((S0+S0')/2,'lower');
assert(flag == 0, 'joint:Prior','Coordinate prior covariance must be positive definite.');
priorJ = L\eye(nP);
priorPrecision = priorJ'*priorJ;
priorLogNormaliser = nP*log(2*pi)/2 + sum(log(diag(L)));

m = m0;
if isfield(opts,'initialMean') && ~isempty(opts.initialMean)
    m = real_vector(opts.initialMean,cfg.complexTolerance,'Starting coordinates');
    assert(numel(m)==nP,'joint:Initial','Initial coordinates have wrong length.');
end
T = numel(y);
sigma = expand_positive(cfg.spectralNoiseStd,T,'spectralNoiseStd');
B = spectral_operators(T,sigma,cfg.gc);
current = evaluate(m);
assert(current.valid,'joint:InitialEvaluation', ...
    'Initial joint-model evaluation failed: %s',current.message);
flowScale = expand_positive(cfg.flowScale,numel(current.flow),'flowScale');
flowPrecision = expand_positive(cfg.precision,numel(current.flow),'equilibrium precision');
flowWeight = sqrt(flowPrecision)./flowScale;
flowLogNormaliser = numel(flowScale)*log(2*pi)/2 ...
    + sum(log(flowScale)) - sum(log(flowPrecision))/2;
% B's higher-order blocks are a composite feature model. Normalisation of
% the base Gaussian data is retained; GC scores are not raw-data evidence.
dataLogNormaliser = T*log(2*pi)/2 + sum(log(sigma));
normaliser = priorLogNormaliser + flowLogNormaliser + dataLogNormaliser;
current = score(current,m);
allm = m;
all_scores = -current.energy-normaliser;
energies = [current.dataEnergy current.flowEnergy current.priorEnergy];
stepNorms = [];
damping = cfg.initialDamping;
accepted = 0;
attempted = 0;
rejected = 0;
stopReason = 'maximum_iterations';
gradientInf = Inf;
fig = [];
if cfg.plots
    fig = figure('Name','Joint spectral/equilibrium inversion','NumberTitle','off');
end

for iteration = 1:maxIter
    attempted = iteration;
    [Jdata,Jflow] = derivatives(m,current);
    gradient = Jdata'*current.dataResidual + Jflow'*current.flowResidual ...
        + priorPrecision*(m-m0);
    H = Jdata'*Jdata + Jflow'*Jflow + priorPrecision;
    H = (H+H')/2;
    gradientInf = norm(gradient,Inf);
    if gradientInf <= cfg.gradientTolerance
        stopReason = 'gradient_tolerance';
        break
    end
    acceptedStep = false;
    for retry = 1:cfg.maxDampingTries
        Hstep = H + damping*diag(max(diag(H),1));
        dm = -(Hstep\gradient);
        if ~all(isfinite(dm)) || gradient'*dm >= 0
            damping = max(1e-8,10*damping);
            continue
        end
        if norm(dm) > cfg.maxStep
            dm = dm*(cfg.maxStep/norm(dm));
        end
        for backtrack = 0:cfg.maxBacktracks
            step = 2^(-backtrack)*dm;
            trialMean = m+step;
            trial = evaluate(trialMean);
            if trial.valid
                trial = score(trial,trialMean);
                threshold = current.energy + cfg.armijo*(gradient'*step);
                if trial.energy <= threshold
                    previousEnergy = current.energy;
                    m = trialMean;
                    current = trial;
                    accepted = accepted+1;
                    allm(:,end+1) = m; %#ok<AGROW>
                    all_scores(end+1) = -current.energy-normaliser; %#ok<AGROW>
                    energies(end+1,:) = ...
                        [current.dataEnergy current.flowEnergy current.priorEnergy]; %#ok<AGROW>
                    stepNorms(end+1) = norm(step); %#ok<AGROW>
                    damping = max(cfg.minDamping,damping/3);
                    acceptedStep = true;
                    break
                end
            end
            rejected = rejected+1;
        end
        if acceptedStep, break; end
        damping = max(1e-8,10*damping);
    end
    if ~acceptedStep
        stopReason = 'no_acceptable_step';
        break
    end
    if cfg.plots && ishandle(fig)
        figure(fig);
        subplot(2,2,1); plot(y,'k'); hold on; plot(current.prediction,'r'); hold off;
        title('Current accepted prediction'); legend('Data','Model');
        subplot(2,2,2); plot(all_scores); title('Accepted log-joint score');
        subplot(2,2,3); semilogy(max(energies,realmin));
        title('Energy components'); legend('Spectral','Equilibrium','Prior');
        subplot(2,2,4); plot(current.flowResidual); title('Weighted flow residual');
        drawnow;
    end
    if cfg.verbose
        fprintf(['joint %3d | score %.6g | data %.4g | equilibrium %.4g ' ...
            '| max scaled flow %.3g | step %.3g\n'],iteration,all_scores(end), ...
            current.dataEnergy,current.flowEnergy, ...
            max(abs(current.flow./flowScale)),norm(step));
    end
    if norm(step) <= tol*(1+norm(m)) && ...
            abs(previousEnergy-current.energy) <= tol*(1+abs(previousEnergy))
        stopReason = 'small_step_and_energy_change';
        break
    end
end

% Recompute prediction, derivatives and covariance at the SAME final point.
final = evaluate(m);
assert(final.valid,'joint:FinalEvaluation','Final evaluation failed: %s',final.message);
final = score(final,m);
[Jdata,Jflow] = derivatives(m,final);
gradient = Jdata'*final.dataResidual + Jflow'*final.flowResidual ...
    + priorPrecision*(m-m0);
H = Jdata'*Jdata + Jflow'*Jflow + priorPrecision;
H = (H+H')/2;
[V,flag] = chol(H,'lower');
assert(flag == 0,'joint:Covariance','Final GN precision is not positive definite.');
covariance = V'\(V\eye(nP));
covariance = (covariance+covariance')/2;
D = zeros(nP);
F = -final.energy-normaliser + nP*log(2*pi)/2 - sum(log(diag(V)));
iter = attempted;
sigma2 = sigma.^2;
info.mode = 'joint_equilibrium_gauss_newton_laplace';
info.covariance = covariance;
info.precision = H;
info.prediction = final.prediction;
info.aux = final.aux;
info.flow = final.flow;
info.scaledFlow = final.flow./flowScale;
info.weightedFlow = final.flowResidual;
info.flowNorm = norm(final.flow);
info.maxScaledFlow = max(abs(info.scaledFlow));
info.energy = final.energy;
info.dataEnergy = final.dataEnergy;
info.equilibriumEnergy = final.flowEnergy;
info.priorEnergy = final.priorEnergy;
info.logJoint = -final.energy-normaliser;
info.laplaceScore = F;
info.scoreInterpretation = 'Gaussian augmented-observation Laplace approximation';
if cfg.gc.order > 0
    info.scoreInterpretation = ...
        'Composite GC-feature Laplace score; not raw-spectrum marginal evidence';
end
info.historyScoreInterpretation = 'Accepted log-joint energy density, without entropy';
info.originalPriorMean = m0;
info.originalPriorCovariance = S0;
info.startingMean = allm(:,1);
info.energyHistory = energies;
info.stepNorms = stepNorms;
info.acceptedSteps = accepted;
info.rejectedTrials = rejected;
info.stopReason = stopReason;
info.gradientInf = norm(gradient,Inf);
info.converged = info.gradientInf <= cfg.gradientTolerance;
info.equilibriumWithinTolerance = info.maxScaledFlow <= cfg.flowTolerance;
info.config = cfg;
info.fdStep = cfg.fdStep;

    function result = evaluate(z)
        result.valid = false;
        result.message = '';
        try
            [yp,aux] = fun(z);
            yp = real_vector(yp,cfg.complexTolerance,'Model spectrum');
            assert(numel(yp)==T,'joint:Prediction','Prediction length changed.');
            assert(isstruct(aux) && isfield(aux,'dx'), ...
                'joint:Flow','Callback second output must contain aux.dx = f(x,u0,P).');
            flow = real_vector(aux.dx,cfg.complexTolerance,'Model flow');
            assert(~isempty(flow),'joint:Flow','Flow residual must be nonempty.');
            result.prediction = yp;
            result.flow = flow;
            result.aux = aux;
            result.valid = true;
        catch ME
            result.message = ME.message;
        end
    end

    function result = score(result,z)
        assert(numel(result.flow)==numel(flowWeight),'joint:Flow','Flow dimension changed.');
        result.dataResidual = B*(result.prediction-y);
        result.flowResidual = flowWeight.*result.flow;
        priorResidual = priorJ*(z-m0);
        result.dataEnergy = .5*sum(result.dataResidual.^2);
        result.flowEnergy = .5*sum(result.flowResidual.^2);
        result.priorEnergy = .5*sum(priorResidual.^2);
        result.energy = result.dataEnergy+result.flowEnergy+result.priorEnergy;
        if ~isfinite(result.energy)
            result.valid = false;
            result.energy = Inf;
        end
    end

    function [Jy,Jf] = derivatives(z,base)
        Jy = zeros(size(B,1),nP);
        Jf = zeros(numel(flowWeight),nP);
        for column = 1:nP
            h = cfg.fdStep*max(1,abs(z(column)));
            zp=z; zm=z;
            zp(column)=zp(column)+h; zm(column)=zm(column)-h;
            plus=evaluate(zp); minus=evaluate(zm);
            if plus.valid && minus.valid
                dy=(plus.prediction-minus.prediction)/(2*h);
                df=(plus.flow-minus.flow)/(2*h);
            elseif plus.valid
                dy=(plus.prediction-base.prediction)/h;
                df=(plus.flow-base.flow)/h;
            elseif minus.valid
                dy=(base.prediction-minus.prediction)/h;
                df=(base.flow-minus.flow)/h;
            else
                error('joint:Derivative', ...
                    'Both perturbations failed for coordinate %d: %s | %s', ...
                    column,plus.message,minus.message);
            end
            Jy(:,column)=B*dy;
            Jf(:,column)=flowWeight.*df;
        end
        assert(all(isfinite(Jy(:))) && all(isfinite(Jf(:))), ...
            'joint:Derivative','Nonfinite complete-model derivatives.');
    end
end


function cfg = joint_defaults(opts)
assert(isfield(opts,'equilibrium') && isstruct(opts.equilibrium), ...
    'joint:Options','opts.equilibrium is required.');
cfg=opts.equilibrium;
defaults.precision=100;
defaults.spectralNoiseStd=[];
defaults.flowScale=[];
defaults.fdStep=1e-4;
defaults.complexTolerance=1e-9;
defaults.gradientTolerance=1e-5;
defaults.flowTolerance=1e-4;
defaults.maxStep=2;
defaults.initialDamping=1e-3;
defaults.minDamping=1e-12;
defaults.maxDampingTries=8;
defaults.maxBacktracks=12;
defaults.armijo=1e-4;
defaults.verbose=true;
names=fieldnames(defaults);
for k=1:numel(names)
    if ~isfield(cfg,names{k}),cfg.(names{k})=defaults.(names{k});end
end
cfg.plots=false;
if isfield(opts,'plots'),cfg.plots=logical(opts.plots);end
cfg.gc=struct('order',0,'dt',1,'lambda',1);
if isfield(opts,'gc') && ~isempty(opts.gc),cfg.gc=opts.gc;end
if ~isfield(cfg.gc,'order'),cfg.gc.order=0;end
if ~isfield(cfg.gc,'dt'),cfg.gc.dt=1;end
if ~isfield(cfg.gc,'lambda') || isempty(cfg.gc.lambda)
    cfg.gc.lambda=ones(cfg.gc.order+1,1);
end
assert(~isempty(cfg.spectralNoiseStd) && ~isempty(cfg.flowScale), ...
    'joint:Scales','Explicit spectralNoiseStd and flowScale are required.');
validateattributes(cfg.gc.order,{'numeric'},{'scalar','integer','>=',0,'<=',4});
validateattributes(cfg.gc.dt,{'numeric'},{'scalar','real','finite','positive'});
positive={'fdStep','complexTolerance','gradientTolerance','flowTolerance', ...
    'maxStep','initialDamping','minDamping'};
for k=1:numel(positive)
    validateattributes(cfg.(positive{k}),{'numeric'}, ...
        {'scalar','real','finite','positive'});
end
validateattributes(cfg.maxDampingTries,{'numeric'},{'scalar','integer','positive'});
validateattributes(cfg.maxBacktracks,{'numeric'},{'scalar','integer','nonnegative'});
validateattributes(cfg.armijo,{'numeric'},{'scalar','>',0,'<',1});
end


function B = spectral_operators(T,sigma,gc)
lambda=gc.lambda(:);
assert(numel(lambda)==gc.order+1 && isreal(lambda) && ...
    all(isfinite(lambda)) && all(lambda>0), ...
    'joint:GC','gc.lambda needs one positive weight per spectral derivative order.');
base=spdiags(1./sigma,0,T,T);
B=sqrt(lambda(1))*base;
if gc.order==0,return;end
assert(T>=3,'joint:GC','Spectral differentiation requires at least three bins.');
op=spdiags([-.5*ones(T,1) .5*ones(T,1)],[-1 1],T,T)/gc.dt;
op(1,:)=0;op(1,1:2)=[-1 1]/gc.dt;
op(end,:)=0;op(end,end-1:end)=[-1 1]/gc.dt;
E=speye(T);
for k=1:gc.order
    E=op*E;
    B=[B;sqrt(lambda(k+1))*base*E]; %#ok<AGROW>
end
end


function v = expand_positive(value,n,name)
v=full(value(:));
if isscalar(v),v=repmat(v,n,1);end
assert(isreal(v) && numel(v)==n && all(isfinite(v)) && all(v>0), ...
    'joint:Scale','%s must be positive scalar or a vector of length %d.',name,n);
end


function v = real_vector(value,tolerance,name)
assert(isnumeric(value) && ~isempty(value) && all(isfinite(value(:))), ...
    'joint:Finite','%s must be numeric, finite and nonempty.',name);
v=full(value(:));
assert(norm(imag(v),Inf)<=tolerance*max(1,norm(real(v),Inf)), ...
    'joint:Complex','%s has a substantive imaginary component.',name);
v=real(v);
end
