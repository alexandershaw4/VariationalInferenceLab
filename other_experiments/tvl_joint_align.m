function aligned = tvl_joint_align(template, value)
% TVL_JOINT_ALIGN Match parameter values by field, never by position.
%
% aligned = tvl_joint_align(template, value)
%
% Struct fields may have a different insertion order, but their names and
% shapes must match exactly. Cells and numeric leaves retain their shape.
% Numeric/complex values are preserved without coercion to real. A vector
% cannot stand in for a parameter structure because its field mapping is
% unknown. The returned structure uses the template's field order at every
% level, so spm_vec(aligned) corresponds to spm_vec(template).

aligned = align_node(template, value, 'parameters');

end


function aligned = align_node(template, value, path)
if isstruct(template)
    assert(isstruct(value) && isequal(size(template), size(value)), ...
        'ngnmm:ParameterShape', 'Structure shape/type mismatch at %s.', path);
    templateFields = fieldnames(template);
    valueFields = fieldnames(value);
    missing = setdiff(templateFields, valueFields);
    extra = setdiff(valueFields, templateFields);
    assert(isempty(missing) && isempty(extra), ...
        'ngnmm:ParameterFields', ...
        'Fields differ at %s. Missing: %s. Extra: %s.', ...
        path, strjoin(missing, ', '), strjoin(extra, ', '));
    aligned = template;
    for element = 1:numel(template)
        elementPath = path;
        if numel(template) > 1
            elementPath = sprintf('%s(%d)', path, element);
        end
        for k = 1:numel(templateFields)
            name = templateFields{k};
            aligned(element).(name) = align_node( ...
                template(element).(name), value(element).(name), ...
                [elementPath '.' name]);
        end
    end
elseif iscell(template)
    assert(iscell(value) && isequal(size(template), size(value)), ...
        'ngnmm:ParameterShape', 'Cell shape/type mismatch at %s.', path);
    aligned = cell(size(template));
    for k = 1:numel(template)
        aligned{k} = align_node(template{k}, value{k}, ...
            sprintf('%s{%d}', path, k));
    end
elseif isnumeric(template) || islogical(template)
    assert((isnumeric(value) || islogical(value)) && ...
        isequal(size(template), size(value)), ...
        'ngnmm:ParameterShape', 'Numeric shape/type mismatch at %s.', path);
    aligned = value;
else
    error('ngnmm:ParameterType', ...
        'Unsupported parameter-template type %s at %s.', class(template), path);
end
end
