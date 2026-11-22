import base64,io,unittest
import numpy as np
import soundfile as sf
from scripts.serve_gemma_audio_round421 import prepare_messages

class AudioCoverageTests(unittest.TestCase):
    def test_long_recording_is_preserved_in_short_segments(self):
        samples=np.linspace(-.25,.25,61*16000+7,dtype=np.float32)
        stream=io.BytesIO();sf.write(stream,np.stack([samples,samples],axis=1),16000,format='WAV',subtype='FLOAT')
        message=dict(role='user',content=[dict(type='input_audio',input_audio=dict(data=base64.b64encode(stream.getvalue()).decode(),format='wav')),dict(type='text',text='Summarize this complete recording.')])
        normalized,audio,proof=prepare_messages([message])
        self.assertEqual(len(audio),3)
        self.assertTrue(all(len(x)<=29*16000 for x in audio))
        np.testing.assert_array_equal(np.concatenate(audio),samples)
        self.assertTrue(proof[0]['complete'])
        self.assertEqual(sum(proof[0]['segment_frames']),len(samples))
        self.assertEqual(normalized[0]['content'][-1]['text'],'Summarize this complete recording.')

    def test_text_and_tool_history_are_retained(self):
        messages=[dict(role='assistant',content='',tool_calls=[dict(id='call1',type='function',function=dict(name='Read',arguments='{"file_path":"/audio.wav"}'))]),dict(role='tool',tool_call_id='call1',content='audio information')]
        normalized,audio,proof=prepare_messages(messages)
        self.assertEqual(normalized,messages);self.assertEqual(audio,[]);self.assertEqual(proof,[])
