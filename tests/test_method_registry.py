import black_box_revelations as bbr
import black_box_revelations_methods as methods


def test_method_registry_lives_in_methods_module_with_monolith_aliases():
    assert bbr.CALCULATION_SUPPORT is methods.CALCULATION_SUPPORT
    assert bbr.METHOD_LIBRARY_LINKS is methods.METHOD_LIBRARY_LINKS
    assert bbr._method_support_contract is methods.method_support_contract
    assert bbr._build_method_support_registry is methods.build_method_support_registry
    assert bbr._canonical_method_name is methods.canonical_method_name
    assert bbr._methods_from_safety_matrix is methods.methods_from_safety_matrix
    assert bbr._attach_method_contracts_to_pipelines is methods.attach_method_contracts_to_pipelines
    assert bbr._attach_method_contracts_to_safety_matrix is methods.attach_method_contracts_to_safety_matrix


def test_method_registry_builds_public_support_contracts():
    registry = methods.build_method_support_registry()
    by_method = {item["method"]: item for item in registry}

    assert by_method["A/B Test"]["support_level"] == "strict_candidate"
    assert by_method["TWFE"]["support_level"] == "navigation_only"
    assert by_method["OLS"]["calculation_support"] == "full"
    assert all(item["reference_implementation"] for item in registry)
    assert not any(item["support_level"] == "strictly_supported" for item in registry)


def test_method_canonicalization_preserves_common_aliases():
    assert methods.canonical_method_name("did") == "Difference in Differences"
    assert methods.canonical_method_name("PSM matching") == "Propensity Score Matching"
    assert methods.canonical_method_name("A/B experiment") == "A/B Test"
    assert methods.canonical_method_name("linear regression") == "OLS"


def test_method_contract_attachment_uses_canonical_method_names():
    contracts = [{"method": "Difference in Differences", "support_level": "mvp_estimator"}]
    pipelines = [{"id": "did", "method": "did"}]
    matrix = [{"method": "Difference in Differences", "decision": "draft"}]

    attached_pipelines = methods.attach_method_contracts_to_pipelines(pipelines, contracts)
    attached_matrix = methods.attach_method_contracts_to_safety_matrix(matrix, contracts)
    public_methods = methods.methods_from_safety_matrix(matrix)

    assert attached_pipelines[0]["method_contract"] == contracts[0]
    assert attached_matrix[0]["method_contract"] == contracts[0]
    assert public_methods == [
        {
            "method": "Difference in Differences",
            "status": "possible",
            "safety_decision": "draft",
            "reason": "",
            "calculation_support": "recognized_only",
        }
    ]
