"""Project measured public I/O onto small anchors and observed exception neighbors."""
import json

from power_agent.direct_action_reference_agent import DirectActionReferenceAgent


class InformativeReferenceObservationAgent(DirectActionReferenceAgent):
    def __init__(self, *args, reference_projection='minimal', **kwargs):
        if reference_projection not in ('minimal', 'original'):
            raise ValueError('Unknown reference projection')
        self.reference_projection = reference_projection
        if kwargs.get('public_oracle'):
            # All screen arms measure the same inputs. The candidate checker
            # ignores this measurement-only option and retains its full suite.
            kwargs['public_oracle'] = dict(kwargs['public_oracle'],
                measurement_anchors=[0, 1, -1, 2, -2, 16, -16])
        super().__init__(*args, **kwargs)

    @classmethod
    def name(cls):
        return 'informative-reference-observation-agent'

    def version(self):
        return '2026.10.13-round50-measured-projection'

    def _reference_receipt(self, result):
        if self.reference_projection == 'original' or result['mode'] != 'binary_i32_f32':
            return super()._reference_receipt(result)
        measured = {r['input_int32']: r for r in result['measured_reference_pairs']}
        exceptions = [r for r in measured.values() if r['ieee_class'] != 'finite'][:2]
        selected = []
        def include(number):
            if number in measured and measured[number] not in selected:
                selected.append(measured[number])
        for row in exceptions:
            include(row['input_int32'])
        for number in (0, 1, -1):
            include(number)
        for row in exceptions:
            for delta in (-1, 1):
                include(row['input_int32'] + delta)
        for number in (2, -2, 16, -16):
            include(number)
        rows = [[r['input_int32'], r['output_float32_hex'], r['ieee_class'],
            r.get('measured_float32_value')] for r in selected[:10]]
        payload = dict(columns=['int32', 'float32_hex_le', 'ieee_class', 'value'],
            measured_reference_pairs=rows, full_branch_coverage_proven=False)
        prefix = '\nPublic reference I/O measurements from actual executions (finite examples): '
        while rows:
            receipt = prefix + json.dumps(payload, separators=(',', ':'))
            tokens = len(self._llm.tokenizer.encode(receipt).ids)
            if tokens <= 300:
                result['projection'] = dict(name='minimal', selected_inputs=[r[0] for r in rows],
                    selected_pairs=len(rows), measured_pairs=len(measured),
                    selection_uses_measured_ieee_class_and_input_only=True)
                return receipt, tokens
            rows.pop()
        return None, 0
