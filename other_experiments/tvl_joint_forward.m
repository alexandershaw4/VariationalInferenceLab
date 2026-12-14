function [prediction,aux,P] = tvl_joint_forward(z,joint)
% Deterministic complete forward evaluation at explicit parameter/state pair.
% No fixed-point solve and no mutable recentering of parameter/state priors.
z=full(z(:));
assert(isreal(z) && all(isfinite(z)) && ...
    numel(z)==numel(joint.coordinatePriorMean),'joint:Coordinates', ...
    'Joint coordinates must be real, finite and have the configured length.');
nQ=joint.nParameters;
p=joint.parameterPrior+joint.parameterBasis*z(1:nQ);
P=spm_unvec(p,joint.parameterTemplate);
x=joint.statePrior;
indices=joint.stateIndices;
positive=joint.positiveStateMask(indices);
dz=z(nQ+1:end);
x(indices)=x(indices)+joint.stateScale(indices).*dz;
logIndices=indices(positive);
x(logIndices)=joint.statePrior(logIndices).* ...
    exp(joint.stateScale(logIndices).*dz(positive));
assert(all(isfinite(x)) && all(x(joint.positiveStateMask)>0), ...
    'joint:State','Transformed states are nonfinite or nonpositive.');
M=joint.model;
M.x=spm_unvec(x,reshape(joint.statePrior,joint.stateShape));
M.fixedpoint=false;
if isfield(M,'solvefixed'),M.solvefixed=false;end
if isfield(M,'sim'),M=rmfield(M,'sim');end
raw=feval(M.IS,P,M,joint.input);
prediction=full(spm_vec(raw));
flow=full(spm_vec(feval(M.f,M.x,joint.config.inputMean,P,M)));
aux.x0=x;
aux.dx=flow;
aux.parameters=P;
aux.stateShape=joint.stateShape;
aux.fixedpointSearch=false;
aux.stateCoordinateJacobian=zeros(numel(x),numel(indices));
derivative=joint.stateScale(indices);
derivative(positive)=x(logIndices).*joint.stateScale(logIndices);
aux.stateCoordinateJacobian(sub2ind(size(aux.stateCoordinateJacobian), ...
    indices(:),(1:numel(indices))'))=derivative;
end
