function [m,V,D,logL,iter,sigma2,allm,all_elbo,info] = ...
    fitVariationalLaplaceThermo_GC_Hodge(y,f,m0,S0,maxIter,tol,opts)
%FITVARIATIONALLAPLACETHERMO_GC_HODGE GC Laplace fit with antisymmetric flow.
% Based on Alexander Shaw's fitVariationalLaplaceThermo_GC.m (supplied
% 1 December 2026). Standalone: no Statistics or Parallel Toolbox required.
%
%   [m,V,D,score,iter,sigma2,allm,scores,info] = ...
%       fitVariationalLaplaceThermo_GC_Hodge(y,f,m0,S0,maxIter,tol,opts)
%
% H = L*L' is a regularised symmetric precision. For g = grad(score),
%   base = L'\(L\g); rot = L'\(S*(L\g)); S' = -S;
%   direction = base + alpha*rot.
% Hence g'*rot = 0 and g'*direction = g'*(H\g) > 0 for nonzero g.
% Backtracking checks the actual objective at each trial. This is an
% antisymmetric optimiser, not a full Hodge decomposition or a sampler.
% No harmonic drift is added. Adaptive H need not yield divergence-free flow.
%
% The seven input positions and first eight output positions are retained.
% V,D ARE PRECISION FACTORS: info.precision = V*V' + D; D is a diagonal
% matrix. Covariance is info.covariance, NOT V*V' + D.
% With adaptive noise, this is an IRLS/conditional-Gaussian working
% covariance, not the inverse Hessian of the integrated robust objective.
% With fixed noise, GN remains approximate for nonlinear models; full
% curvature is numerical, regularised and possibly rank-approximated.
%
% SCORE CONTRACT: the legacy names logL/all_elbo now hold a consistent
% penalised objective, WITHOUT a curvature/entropy term. In adaptive-noise
% mode it is the negative integrated robust loss whose gradient matches the
% original variance law. It is not an ELBO or model evidence. A conditional
% Gaussian Laplace diagnostic is returned as info.laplace_score_proxy.
% The inherited 'Thermo' name does not imply a temperature ladder or TI.
%
% Existing options:
%   gc.order=3; gc.dt=1; gc.lambda=[]; gc.op='fd2'; gc.boundary='rep'.
%   varpercthresh=.01 (0 keeps full precision); plots=1.
%   hessian_method='gn' | 'full' | 'hybrid'; hessian_blend=.25;
%   hess_step_scale=1e-4. Full/hybrid Hessians hold current noise fixed.
% f(m) returns T predictions. By default only its FIRST output is requested;
% any second model output may be a Jacobian or other auxiliary result.
% gc.model_derivatives=true explicitly enables [yp,dY]=f(m), accepting
% T-by-q dY or a cell array of q T-vectors of SAMPLE-AXIS derivatives.
% Numerical parameter Jacobians differentiate the complete GC prediction.
%
% New opts.hodge fields:
%   enabled=true; strength=.15; decay=.98; fallback=true; matrix=[].
%   Default S pairs adjacent coordinates after Cholesky whitening. A custom
%   real P-by-P skew matrix is allowed and normalised to spectral norm one.
%   strength=0 or enabled=false selects the same corrected baseline solver.
%   alpha(iter) = strength*decay^(iter-1). No random numbers are consumed.
% New options:
%   max_step=1; verbose=true; jac_step_scale=1e-6; precision_floor=1e-10.
%   line_search.max_backtracks=20; shrink=.5; armijo=1e-4.
%   prior.smooth_covariance=true; prior.length_scale=2; prior.jitter=1e-6.
%     Set smooth_covariance=false to use S0 itself as the prior covariance.
%   noise.mode='adaptive' | 'fixed'; noise.sigma2=1 (fixed mode only).
%     Fixed variance: scalar, T-vector repeated per order, or (q+1)T-vector.
%   noise.nu=3; noise.beta=1e-3; noise.floor=1e-6 (adaptive mode).
%
% info.exitflag: 1 gradient convergence, 0 iteration limit, -1 failed line
% search, -2 step stagnation. iter counts ACCEPTED mean updates. allm and
% all_elbo include the initial state, followed only by accepted states.
% GC derivatives act on y(:) as in the supplied routine; channels are not
% separated automatically. Nonunit dt and per-order weights are respected.

if nargin < 7 || isempty(opts), opts=struct; end
opts = defaults(opts);
validate_inputs();
y=y(:); m0=m0(:); m=m0; T=numel(y); P=numel(m);
q=opts.gc.order; n=T*(q+1);
E=gc_operators(T,q,opts.gc.dt,opts.gc.op,opts.gc.boundary);
if isempty(opts.gc.lambda)
    lam=(opts.gc.dt.^(-2*(0:q))).';
else
    lam=opts.gc.lambda(:);
end
if numel(lam)~=q+1 || any(~isfinite(lam)) || any(lam<=0)
    error('ThermoVLHodge:Weights','gc.lambda must have q+1 positive finite entries.');
end
% Predictions/residuals are stacked ORDER FIRST, then samples.
weights=kron(lam,ones(T,1)); sqrtweights=sqrt(weights);
data_gc=zeros(n,1);
for j=1:q+1, data_gc((j-1)*T+(1:T))=E{j}*y; end
prior_cov=(S0+S0')/2;
if opts.prior.smooth_covariance
    ix=(1:P).'; distance=bsxfun(@minus,ix,ix.');
    prior_cov=prior_cov+exp(-distance.^2/(2*opts.prior.length_scale^2)) ...
        +opts.prior.jitter*eye(P);
end
[Lp,flag]=chol(prior_cov,'lower');
if flag~=0, error('ThermoVLHodge:Prior','Effective prior covariance must be positive definite.'); end
prior_precision=Lp'\(Lp\eye(P));
S=skew_operator(P,opts.hodge.matrix);
if strcmp(opts.noise.mode,'fixed')
    fixed_var=opts.noise.sigma2(:);
    if isscalar(fixed_var), fixed_var=repmat(fixed_var,n,1);
    elseif numel(fixed_var)==T, fixed_var=repmat(fixed_var,q+1,1);
    end
    if numel(fixed_var)~=n || any(~isfinite(fixed_var)) || any(fixed_var<=0)
        error('ThermoVLHodge:Noise','Fixed sigma2 must be positive: scalar, T-vector or GC vector.');
    end
else
    fixed_var=[];
end
model_calls=0;
state=evaluate(m); lin=linearise(m,state);
allm=m; all_elbo=state.score;
info=struct; info.exitflag=0; info.message='Iteration limit reached.';
info.rotation_tangency=[]; info.rotation_strength=[];
info.accepted_step_scale=[]; info.fallback=[]; info.directional_slope=[];
info.gradient_norm=[]; info.curvature_repair=[]; info.retained_rank=[];
info.step_norm=[]; info.backtracks=[];
iter=0; attempts=0; fw=[];
if opts.plots, fw=figure('Name','ThermoVL GC Hodge','Position',[140 140 1300 700]); end

for it=1:maxIter
    z=lin.L\lin.g;
    gradnorm=norm(z);
    if gradnorm<=tol
        info.exitflag=1; info.message='Whitened gradient tolerance reached.'; break;
    end
    attempts=attempts+1;
    base=lin.L'\z;
    rot=lin.L'\(S*z);
    alpha=0;
    if opts.hodge.enabled, alpha=opts.hodge.strength*opts.hodge.decay^(it-1); end
    direction=base+alpha*rot;
    [accepted,mtrial,trial,step,backtracks,slope]=search(direction);
    used_fallback=false;
    if ~accepted && alpha~=0 && opts.hodge.fallback
        used_fallback=true;
        [accepted,mtrial,trial,step,extra,slope]=search(base);
        backtracks=backtracks+extra;
    end
    info.rotation_tangency(end+1)=lin.g'*rot;
    info.rotation_strength(end+1)=alpha;
    info.accepted_step_scale(end+1)=step;
    info.fallback(end+1)=used_fallback;
    info.directional_slope(end+1)=slope;
    info.gradient_norm(end+1)=gradnorm;
    info.curvature_repair(end+1)=lin.repair;
    info.retained_rank(end+1)=size(lin.V,2);
    info.backtracks(end+1)=backtracks;
    if ~accepted
        info.step_norm(end+1)=0;
        info.exitflag=-1; info.message='Line search failed; last accepted state returned.'; break;
    end
    displacement=mtrial-m;
    m=mtrial; state=trial; iter=iter+1;
    allm(:,end+1)=m; all_elbo(end+1)=state.score;
    info.step_norm(end+1)=norm(displacement);
    lin=linearise(m,state); % Recompute ALL posterior quantities at accepted m.
    if opts.verbose
        fprintf('it %3d | objective %.8g | step %.3e | rotation %.3g\n', ...
            it,state.score,norm(displacement),alpha);
    end
    if opts.plots, show_progress(); end
    if norm(lin.L\lin.g)<=tol
        info.exitflag=1; info.message='Whitened gradient tolerance reached.'; break;
    end
    if norm(displacement)<=eps^(2/3)*(1+norm(m))
        info.exitflag=-2; info.message='Step stagnation before gradient convergence.'; break;
    end
end
% lin and state always correspond to the returned mean, including rejection.
V=lin.V; D=lin.D; sigma2=state.sigma2; logL=state.score;
info.precision=lin.H;
info.covariance=lin.L'\(lin.L\eye(P));
info.covariance=(info.covariance+info.covariance')/2;
info.covariance_kind='Regularised conditional Gaussian/IRLS working covariance';
if strcmp(opts.noise.mode,'fixed')
    info.covariance_kind='Regularised Gaussian curvature approximation';
end
info.gradient=lin.g; info.final_gradient_norm=norm(lin.L\lin.g);
info.objective_history=all_elbo;
info.objective_name='Penalised robust objective (no entropy/evidence)';
if strcmp(opts.noise.mode,'fixed')
    info.objective_name='Gaussian log joint (likelihood normaliser included, prior normaliser omitted)';
end
info.conditional_gaussian_score=state.gaussian_score;
info.logdet_precision=2*sum(log(diag(lin.L)));
info.laplace_score_proxy=state.gaussian_score-.5*info.logdet_precision;
info.prior_covariance=prior_cov; info.prior_precision=prior_precision;
info.gc_weights=weights; info.skew_matrix=S; info.options=opts;
info.model_evaluations=model_calls; info.attempted_iterations=attempts;
info.accepted_iterations=iter; info.final_curvature_repair=lin.repair;
if opts.verbose, fprintf('%s Accepted updates: %d.\n',info.message,iter); end

    function [stack,orders]=predict(mm)
        % A second model output is not necessarily a GC derivative. Only
        % request it when explicitly enabled; otherwise construct E^k*yp.
        model_calls=model_calls+1;
        if q>0 && opts.gc.model_derivatives
            [yp,dy]=f(mm);
        else
            yp=f(mm); dy=[];
        end
        yp=yp(:);
        if numel(yp)~=T
            error('ThermoVLHodge:Model','f(m) must return T predictions.');
        end
        if ~isreal(yp)
            error('ThermoVLHodge:NonrealPrediction','Model prediction left its real-valued domain.');
        end
        orders=cell(q+1,1); orders{1}=yp; stack=zeros(n,1); stack(1:T)=yp;
        for jj=1:q
            value=[];
            if iscell(dy)
                if numel(dy)>=jj, value=dy{jj}; end
            elseif ~isempty(dy)
                if size(dy,1)~=T
                    error('ThermoVLHodge:Derivatives', ...
                        ['gc.model_derivatives=true requires numeric dY with T rows. ' ...
                         'Use false for models whose second output is auxiliary.']);
                end
                if size(dy,2)>=jj, value=dy(:,jj); end
            end
            if isempty(value), value=E{jj+1}*yp; end
            value=value(:);
            if numel(value)~=T
                error('ThermoVLHodge:Derivatives','Each supplied derivative must be a T-vector.');
            end
            if ~isreal(value)
                error('ThermoVLHodge:NonrealPrediction','Model derivative left its real-valued domain.');
            end
            orders{jj+1}=value; stack(jj*T+(1:T))=value;
        end
    end

    function st=evaluate(mm)
        [prediction,orders]=predict(mm);
        residual=data_gc-prediction;
        delta=mm-m0;
        prior_penalty=.5*(delta'*prior_precision*delta);
        if strcmp(opts.noise.mode,'adaptive')
            rr=residual.^2; beta=opts.noise.beta; nu=opts.noise.nu;
            variance=max(opts.noise.floor,(rr+beta)./(nu+rr/2));
            % Integral of r/sigma2(r). floor is validated to be inactive.
            rho=rr/4+(nu/2-beta/4)*log1p(rr/beta);
            score=-sum(weights.*rho)-prior_penalty;
        else
            variance=fixed_var;
            score=-.5*sum(weights.*residual.^2./variance ...
                +log(2*pi*variance./weights))-prior_penalty;
        end
        gaussian_score=-.5*sum(weights.*residual.^2./variance ...
            +log(2*pi*variance./weights))-prior_penalty;
        st=struct('score',score,'residual',residual,'sigma2',variance, ...
            'gaussian_score',gaussian_score,'orders',{orders});
    end

    function lc=linearise(mm,st)
        if ~isfinite(st.score) || any(~isfinite(st.residual))
            error('ThermoVLHodge:Nonfinite','Accepted/initial model state is nonfinite.');
        end
        J=zeros(n,P); dh=opts.jac_step_scale*(1+abs(mm));
        for pp=1:P
            xp=mm; xm=mm; xp(pp)=xp(pp)+dh(pp); xm(pp)=xm(pp)-dh(pp);
            J(:,pp)=(predict(xp)-predict(xm))/(2*dh(pp));
        end
        if any(~isfinite(J(:)))
            error('ThermoVLHodge:Jacobian','Finite-difference Jacobian is nonfinite.');
        end
        precision_weights=weights./st.sigma2;
        Jw=bsxfun(@times,J,sqrt(precision_weights));
        Hgn=Jw'*Jw;
        gradient=J'*(precision_weights.*st.residual)-prior_precision*(mm-m0);
        switch opts.hessian_method
            case 'gn', Hdata=Hgn;
            case 'full', Hdata=data_hessian(mm,st.sigma2);
            case 'hybrid'
                Hdata=(1-opts.hessian_blend)*Hgn ...
                    +opts.hessian_blend*data_hessian(mm,st.sigma2);
        end
        [HH,LL,VV,DD,repair]=precision_factors(Hdata+prior_precision, ...
            opts.varpercthresh,opts.precision_floor);
        lc=struct('g',gradient,'H',HH,'L',LL,'V',VV,'D',DD,'repair',repair);
    end

    function Hdata=data_hessian(mm,variance)
        % Preserve full/hybrid semantics: noise held fixed locally.
        h=min(1e-2,max(1e-6,opts.hess_step_scale*(1+abs(mm))));
        Hdata=zeros(P); center=data_cost(mm,variance);
        for aa=1:P
            da=zeros(P,1); da(aa)=h(aa);
            Hdata(aa,aa)=(data_cost(mm+da,variance)-2*center ...
                +data_cost(mm-da,variance))/h(aa)^2;
            for bb=aa+1:P
                db=zeros(P,1); db(bb)=h(bb);
                val=(data_cost(mm+da+db,variance)-data_cost(mm+da-db,variance) ...
                    -data_cost(mm-da+db,variance)+data_cost(mm-da-db,variance)) ...
                    /(4*h(aa)*h(bb));
                Hdata(aa,bb)=val; Hdata(bb,aa)=val;
            end
        end
    end

    function value=data_cost(mm,variance)
        residual=data_gc-predict(mm);
        value=.5*sum(weights.*residual.^2./variance);
    end

    function [ok,mt,st,step,backs,slope]=search(direction)
        direction=direction*min(1,opts.max_step/max(norm(direction),realmin));
        slope=lin.g'*direction; ok=false; mt=m; st=state; step=0; backs=0;
        if ~isfinite(slope) || slope<=0, return; end
        trialstep=1;
        for bt=0:opts.line_search.max_backtracks
            candidate=m+trialstep*direction;
            valid_trial=true;
            try
                candidate_state=evaluate(candidate);
            catch err
                if strcmp(err.identifier,'ThermoVLHodge:NonrealPrediction') ...
                        || strcmp(err.identifier,'ThermoVLHodge:Domain')
                    valid_trial=false;
                else
                    rethrow(err); % Shape errors and unrelated model bugs are actionable.
                end
            end
            if valid_trial && isfinite(candidate_state.score) && candidate_state.score>= ...
                    state.score+opts.line_search.armijo*trialstep*slope
                ok=true; mt=candidate; st=candidate_state; step=trialstep; backs=bt; return;
            end
            trialstep=trialstep*opts.line_search.shrink;
        end
        backs=opts.line_search.max_backtracks;
    end

    function show_progress()
        figure(fw); clf; cols=max(2,q+1);
        for jj=1:q+1
            subplot(2,cols,jj); rows=(jj-1)*T+(1:T);
            plot(1:T,data_gc(rows),'k',1:T,state.orders{jj},'r','LineWidth',1);
            title(sprintf('GC order %d',jj-1)); grid on;
        end
        subplot(2,cols,cols+1); plot(0:iter,all_elbo,'-o');
        title('Penalised objective'); xlabel('Accepted update'); grid on;
        subplot(2,cols,cols+2); plot(info.rotation_strength,'-o');
        title('Rotation strength'); xlabel('Attempted update'); grid on; drawnow;
    end

    function validate_inputs()
        if ~isa(f,'function_handle'), error('ThermoVLHodge:Input','f must be a function handle.'); end
        if isempty(y) || ~isnumeric(y) || ~isreal(y) || any(~isfinite(y(:)))
            error('ThermoVLHodge:Input','y must contain finite real observations.');
        end
        if isempty(m0) || ~isnumeric(m0) || ~isnumeric(S0) ...
                || ~isreal(m0) || any(~isfinite(m0(:))) ...
                || ~isvector(m0) || ~isequal(size(S0),[numel(m0),numel(m0)]) ...
                || ~isreal(S0) || any(~isfinite(S0(:)))
            error('ThermoVLHodge:Input','m0 and S0 must be finite real mean/covariance of matching size.');
        end
        if norm(S0-S0','fro')>1e-10*max(1,norm(S0,'fro'))
            error('ThermoVLHodge:Prior','S0 must be symmetric.');
        end
        positive_scalar(tol,'tol'); positive_scalar(maxIter,'maxIter');
        if maxIter~=fix(maxIter), error('ThermoVLHodge:Input','maxIter must be an integer.'); end
        if ~isnumeric(opts.gc.order) || ~isreal(opts.gc.order) ...
                || ~isscalar(opts.gc.order) || ~isfinite(opts.gc.order) ...
                || opts.gc.order<0 || opts.gc.order~=fix(opts.gc.order)
            error('ThermoVLHodge:Input','gc.order must be a nonnegative integer.');
        end
        positive_scalar(opts.gc.dt,'gc.dt'); positive_scalar(opts.max_step,'max_step');
        positive_scalar(opts.precision_floor,'precision_floor');
        positive_scalar(opts.jac_step_scale,'jac_step_scale');
        positive_scalar(opts.hess_step_scale,'hess_step_scale');
        positive_scalar(opts.prior.length_scale,'prior.length_scale');
        positive_scalar(opts.noise.nu,'noise.nu'); positive_scalar(opts.noise.beta,'noise.beta');
        positive_scalar(opts.noise.floor,'noise.floor');
        if opts.noise.floor>min(opts.noise.beta/opts.noise.nu,2)
            error('ThermoVLHodge:Noise','noise.floor must not clip the adaptive variance law.');
        end
        in_range(opts.varpercthresh,0,1,'varpercthresh');
        in_range(opts.hessian_blend,0,1,'hessian_blend');
        in_range(opts.hodge.strength,0,Inf,'hodge.strength');
        in_range(opts.hodge.decay,0,1,'hodge.decay');
        in_range(opts.prior.jitter,0,Inf,'prior.jitter');
        in_range(opts.line_search.max_backtracks,0,Inf,'line_search.max_backtracks');
        if opts.line_search.max_backtracks~=fix(opts.line_search.max_backtracks)
            error('ThermoVLHodge:Input','line_search.max_backtracks must be a nonnegative integer.');
        end
        positive_scalar(opts.line_search.shrink,'line_search.shrink');
        positive_scalar(opts.line_search.armijo,'line_search.armijo');
        if opts.line_search.shrink<=0 || opts.line_search.shrink>=1 ...
                || opts.line_search.armijo<=0 || opts.line_search.armijo>=1
            error('ThermoVLHodge:Input','Line-search shrink and armijo must lie strictly between 0 and 1.');
        end
        boolean_scalar(opts.plots,'plots'); boolean_scalar(opts.verbose,'verbose');
        boolean_scalar(opts.gc.model_derivatives,'gc.model_derivatives');
        boolean_scalar(opts.hodge.enabled,'hodge.enabled');
        boolean_scalar(opts.hodge.fallback,'hodge.fallback');
        boolean_scalar(opts.prior.smooth_covariance,'prior.smooth_covariance');
        if ~any(strcmp(opts.gc.op,{'fd1','fd2'})) ...
                || ~any(strcmp(opts.gc.boundary,{'rep','mirror','zero'})) ...
                || ~any(strcmp(opts.hessian_method,{'gn','full','hybrid'})) ...
                || ~any(strcmp(opts.noise.mode,{'adaptive','fixed'}))
            error('ThermoVLHodge:Input','Unknown GC scheme/boundary, Hessian method or noise mode.');
        end
    end
end

function o=defaults(o)
if ~isstruct(o) || ~isscalar(o), error('ThermoVLHodge:Options','opts must be a scalar struct.'); end
o=fill(o,struct('plots',1,'verbose',true,'varpercthresh',.01, ...
    'hessian_method','gn','hessian_blend',.25,'hess_step_scale',1e-4, ...
    'jac_step_scale',1e-6,'max_step',1,'precision_floor',1e-10));
names={'gc','hodge','line_search','noise','prior'};
values={struct('order',3,'dt',1,'lambda',[],'op','fd2','boundary','rep', ...
        'model_derivatives',false), ...
    struct('enabled',true,'strength',.15,'decay',.98,'matrix',[],'fallback',true), ...
    struct('max_backtracks',20,'shrink',.5,'armijo',1e-4), ...
    struct('mode','adaptive','sigma2',1,'nu',3,'beta',1e-3,'floor',1e-6), ...
    struct('smooth_covariance',true,'length_scale',2,'jitter',1e-6)};
for k=1:numel(names)
    name=names{k};
    if ~isfield(o,name) || isempty(o.(name)), o.(name)=struct; end
    if ~isstruct(o.(name)) || ~isscalar(o.(name))
        error('ThermoVLHodge:Options','opts.%s must be a scalar struct.',name);
    end
    o.(name)=fill(o.(name),values{k});
end
o.hessian_method=lower(char(o.hessian_method));
o.noise.mode=lower(char(o.noise.mode));
o.gc.op=lower(char(o.gc.op)); o.gc.boundary=lower(char(o.gc.boundary));
end

function a=fill(a,b)
names=fieldnames(b);
for k=1:numel(names)
    name=names{k}; if ~isfield(a,name), a.(name)=b.(name); end
end
end

function S=skew_operator(P,input)
if isempty(input)
    S=zeros(P);
    for j=1:2:P-1, S(j,j+1)=-1; S(j+1,j)=1; end
else
    if ~isnumeric(input) || ~isequal(size(input),[P P]) ...
            || ~isreal(input) || any(~isfinite(input(:)))
        error('ThermoVLHodge:Skew','hodge.matrix must be a finite real P-by-P matrix.');
    end
    if norm(input+input','fro')>1e-10*max(1,norm(input,'fro'))
        error('ThermoVLHodge:Skew','hodge.matrix must be skew-symmetric.');
    end
    S=full((input-input')/2);
    scale=norm(S,2); if scale>0, S=S/scale; end
end
end

function [H,L,V,D,repair]=precision_factors(H,threshold,floor_fraction)
H=full((H+H')/2);
if any(~isfinite(H(:))), error('ThermoVLHodge:Curvature','Curvature is nonfinite.'); end
[U,B]=eig(H); vals=real(diag(B));
floor_value=floor_fraction*max(1,max(abs(vals)));
repair=sum(vals<floor_value); vals=max(vals,floor_value);
[vals,order]=sort(vals,'descend'); U=U(:,order);
rank_kept=max(1,sum(vals>=threshold*vals(1)));
V=bsxfun(@times,U(:,1:rank_kept),sqrt(vals(1:rank_kept)).');
if rank_kept==numel(vals)
    D=zeros(size(H));
else
    full_diagonal=sum(bsxfun(@times,U.^2,vals.'),2);
    D=diag(max(full_diagonal-sum(V.^2,2),floor_value));
end
H=V*V'+D; H=(H+H')/2;
[L,flag]=chol(H,'lower');
if flag~=0
    % Keep the output factorisation and actual solve precisely consistent.
    jitter=floor_value;
    for attempt=1:8
        [L,flag]=chol(H+jitter*eye(size(H)),'lower');
        if flag==0, D=D+jitter*eye(size(H)); H=V*V'+D; return; end
        jitter=jitter*10;
    end
    error('ThermoVLHodge:Curvature','Could not construct a positive definite precision.');
end
end

function E=gc_operators(T,q,dt,scheme,boundary)
E=cell(q+1,1); E{1}=speye(T); if q==0, return; end
e=ones(T,1);
if strcmp(scheme,'fd1'), A=spdiags([-e e],[0 1],T,T);
else, A=spdiags([-.5*e .5*e],[-1 1],T,T);
end
if T==1
    A=sparse(1,1);
elseif strcmp(boundary,'rep') || strcmp(boundary,'mirror')
    A(1,:)=0; A(T,:)=0;
    A(1,1)=-1; A(1,2)=1; A(T,T-1)=-1; A(T,T)=1;
end
A=A/dt;
for j=2:q+1, E{j}=A*E{j-1}; end
end

function positive_scalar(value,name)
if ~isnumeric(value) || ~isreal(value) || ~isscalar(value) || ~isfinite(value) || value<=0
    error('ThermoVLHodge:Input','%s must be a positive finite scalar.',name);
end
end

function in_range(value,lo,hi,name)
if ~isnumeric(value) || ~isreal(value) || ~isscalar(value) || ~isfinite(value) || value<lo || value>hi
    error('ThermoVLHodge:Input','%s is out of range.',name);
end
end

function boolean_scalar(value,name)
if ~(isnumeric(value) || islogical(value)) || ~isreal(value) ...
        || ~isscalar(value) || ~isfinite(value) || ~(value==0 || value==1)
    error('ThermoVLHodge:Input','%s must be scalar true/false or 0/1.',name);
end
end
