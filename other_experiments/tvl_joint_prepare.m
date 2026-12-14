function [joint,DCM] = tvl_joint_prepare(DCM)
% Build immutable prior-centred coordinates for joint parameter/state fitting.
% This function does not optimise or solve for a fixed point.
assert(isfield(DCM,'M') && isfield(DCM.M,'joint'), ...
    'joint:Configuration','Set DCM.M.joint.enabled=true.');
cfg=DCM.M.joint;
if ~isfield(DCM,'xU'),DCM.xU=struct;end
defaults.enabled=true;
defaults.stateMask=[];
defaults.stateScale=[];
defaults.statePriorVariance=1;
defaults.statePriorMean=[];
defaults.initialState=[];
defaults.initialParameters=[];
defaults.positiveStateMask=[];
defaults.flowScale=[];
defaults.timeScale=.01;
defaults.precision=100;
defaults.spectralNoiseStd=[];
defaults.inputMean=0;
defaults.gc=struct('order',0,'dt',1,'lambda',1);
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
unknown=setdiff(fieldnames(cfg),names);
assert(isempty(unknown),'joint:Configuration', ...
    'Unknown DCM.M.joint field(s): %s',strjoin(unknown,', '));
for k=1:numel(names)
    if ~isfield(cfg,names{k}),cfg.(names{k})=defaults.(names{k});end
end
assert(isscalar(cfg.enabled) && isreal(cfg.enabled) && cfg.enabled==1, ...
    'joint:Configuration','joint.enabled must be true for joint preparation.');
validateattributes(cfg.timeScale,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(cfg.inputMean,{'numeric'},{'real','finite','nonempty'});
pE=DCM.M.pE;
p0=full(spm_vec(pE));
assert(all(isfinite(p0)),'joint:Prior','Prior parameter means must be finite.');
rawC=DCM.M.pC;
if isstruct(rawC) || iscell(rawC)
    aligned=tvl_joint_align(pE,rawC);
    variance=full(spm_vec(aligned));
    assert(isreal(variance) && all(isfinite(variance)) && all(variance>=0), ...
        'joint:Prior','Prior variances must be real, finite and nonnegative.');
    C0=diag(variance);
    DCM.M.pC=aligned;
else
    C0=full(rawC);
    if isvector(C0) && numel(C0)==numel(p0),C0=diag(C0);end
end
n=numel(p0);
assert(isequal(size(C0),[n n]) && isreal(C0) && all(isfinite(C0(:))), ...
    'joint:Prior','Prior covariance must match the full pE vector.');
assert(norm(C0-C0','fro')<=1e-10*max(norm(C0,'fro'),realmin), ...
    'joint:Prior','Prior covariance is not symmetric.');
C0=(C0+C0')/2;
[U,E]=eig(C0);
ev=real(diag(E));
scale=max(abs(ev));
assert(min(ev)>=-1e-10*max(scale,realmin),'joint:Prior','Prior covariance is not PSD.');
if scale>0,active=ev>n*eps(scale);else,active=false(size(ev));end
% Whitened additive coordinates: P = pE + W*q, q ~ N(0,I).
W=U(:,active)*diag(sqrt(ev(active)));
nQ=size(W,2);

shape=size(DCM.M.x);
xPrior=DCM.M.x;
if ~isempty(cfg.statePriorMean)
    assert(numel(cfg.statePriorMean)==numel(xPrior), ...
        'joint:State','statePriorMean has incorrect length.');
    xPrior=reshape(cfg.statePriorMean,shape);
end
xPrior=full(spm_vec(xPrior));
assert(isreal(xPrior) && all(isfinite(xPrior)), ...
    'joint:State','State prior must be real and finite.');
nState=numel(xPrior);
mask=cfg.stateMask;
if isempty(mask)
    mask=true(nState,1);
else
    mask=logical_mask(mask,nState,'stateMask');
end
indices=find(mask);
assert(~isempty(indices),'joint:State','At least one state must be estimated.');
positive=cfg.positiveStateMask;
if isempty(positive)
    positive=false(shape);
    if ~isempty(strfind(func2str(DCM.M.f),'tc_ngnmm_fx')) && size(DCM.M.x,3)==4
        positive(:,:,1)=true; % R, firing rates
        positive(:,:,3)=true; % g, incoming conductance
    end
    positive=positive(:);
else
    positive=logical_mask(positive,nState,'positiveStateMask');
end
assert(all(xPrior(positive)>0),'joint:State', ...
    'Log-transformed states need a strictly positive prior/reference state.');
stateScale=cfg.stateScale;
if isempty(stateScale)
    stateScale=max(abs(xPrior),1);
    stateScale(positive)=1; % One log unit; other entries are native units.
else
    stateScale=expand_positive(stateScale,nState,'stateScale');
end
stateVariance=expand_positive(cfg.statePriorVariance,numel(indices), ...
    'statePriorVariance');
nativeScale=stateScale;
nativeScale(positive)=xPrior(positive).*stateScale(positive);
if isempty(cfg.flowScale)
    cfg.flowScale=nativeScale/cfg.timeScale;
else
    cfg.flowScale=expand_positive(cfg.flowScale,nState,'flowScale');
end
cfg.precision=expand_positive(cfg.precision,nState,'precision');
y=full(spm_vec(DCM.xY.y));
assert(~isempty(y) && all(isfinite(y)), ...
    'joint:Data','Observed spectral data must be finite and nonempty.');
assert(norm(imag(y),Inf)<=cfg.complexTolerance*max(1,norm(real(y),Inf)), ...
    'joint:Data','This mode requires a real spectrum/feature vector.');
y=real(y);
automaticSigma=isempty(cfg.spectralNoiseStd);
if automaticSigma
    cfg.spectralNoiseStd=max(.05*norm(y)/sqrt(numel(y)),sqrt(eps));
end
cfg.spectralNoiseStd=expand_positive(cfg.spectralNoiseStd,numel(y),'spectralNoiseStd');

model=DCM.M;
model.fixedpoint=false;
if isfield(model,'solvefixed'),model.solvefixed=false;end
if isfield(model,'sim'),model=rmfield(model,'sim');end
joint.enabled=true;
joint.config=cfg;
joint.parameterTemplate=pE;
joint.parameterPrior=p0;
joint.parameterPriorCovariance=C0;
joint.parameterBasis=W;
joint.nParameters=nQ;
joint.nStateCoordinates=numel(indices);
joint.statePrior=xPrior;
joint.stateShape=shape;
joint.stateIndices=indices;
joint.positiveStateMask=positive;
joint.stateScale=stateScale;
joint.coordinatePriorMean=zeros(nQ+numel(indices),1);
joint.coordinatePriorCovariance=diag([ones(nQ,1);stateVariance]);
joint.model=model;
joint.input=DCM.xU;
joint.observed=y;
joint.dataTemplate=DCM.xY.y;
joint.automaticSpectralNoiseScale=automaticSigma;
joint.stages={};
joint.priorFieldOrderChanged=isstruct(rawC) && ...
    ~isequal(fieldnames(rawC),fieldnames(pE));

start=joint.coordinatePriorMean;
if ~isempty(cfg.initialParameters)
    P=cfg.initialParameters;
    if isnumeric(P),P=spm_unvec(P,pE);end
    P=tvl_joint_align(pE,P);
    delta=full(spm_vec(P))-p0;
    assert(norm(imag(delta),Inf)<=cfg.complexTolerance*max(1,norm(real(delta),Inf)), ...
        'joint:Initial','Starting parameters change a fixed imaginary branch.');
    q=W\real(delta);
    assert(norm(W*q-real(delta))<=1e-8*max(1,norm(delta)), ...
        'joint:Initial','Starting parameter changes lie outside the prior-supported subspace.');
    start(1:nQ)=q;
end
if ~isempty(cfg.initialState)
    xs=full(spm_vec(cfg.initialState));
    assert(numel(xs)==nState && isreal(xs) && all(isfinite(xs)), ...
        'joint:Initial','initialState has incorrect size or values.');
    assert(all(xs(positive)>0),'joint:Initial','Positive states need positive initial values.');
    ds=(xs-xPrior)./stateScale;
    ds(positive)=log(xs(positive)./xPrior(positive))./stateScale(positive);
    assert(all(abs(xs(~mask)-xPrior(~mask))<=1e-10*max(1,abs(xPrior(~mask)))), ...
        'joint:Initial','initialState changes a state excluded by stateMask.');
    start(nQ+1:end)=ds(indices);
end
joint.initialCoordinates=start;
joint.lastCoordinates=start;
end


function mask = logical_mask(value,n,name)
if islogical(value)
    assert(numel(value)==n,'joint:Mask','%s must have one flag per state.',name);
    mask=value(:);
else
    validateattributes(value,{'numeric'},{'vector','integer','>=',1,'<=',n});
    mask=false(n,1);mask(value)=true;
end
end


function v = expand_positive(value,n,name)
v=full(value(:));
if isscalar(v),v=repmat(v,n,1);end
assert(isreal(v) && numel(v)==n && all(isfinite(v)) && all(v>0), ...
    'joint:Scale','%s must be positive scalar or a vector of length %d.',name,n);
end
