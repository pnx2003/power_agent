from pnx.canonical_shell_state import _canonical_variables


def test_unknown_bash_declaration_is_compared_as_opaque_state():
    unusual = "declare -? future_bash_state=value"
    assert _canonical_variables(unusual) == (unusual,)


def test_unknown_bash_declaration_still_affects_equivalence():
    assert _canonical_variables("declare -? state=one") != _canonical_variables(
        "declare -? state=two"
    )
