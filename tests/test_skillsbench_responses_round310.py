import asyncio,json,unittest
from power_agent.responses_compat_round310 import chat_request,response_object,stream
from power_agent.skillsbench_feedback_signal_round310 import tool_error
class AdapterTests(unittest.TestCase):
 def test_litellm_call_before_text_is_one_assistant_turn(self):
  request={'input':[{'role':'user','content':'Create the output.'},{'type':'function_call','call_id':'read1','name':'Read','arguments':'{"file_path":"/app/input.txt"}'},{'type':'message','role':'assistant','content':[{'type':'output_text','text':'I need to inspect the input.'},{'type':'output_text','text':'Reading the file.'}]},{'type':'function_call_output','call_id':'read1','output':'input data'}]}
  messages=chat_request(request)['messages']
  self.assertEqual([m['role'] for m in messages],['user','assistant','tool'])
  self.assertEqual(messages[1]['tool_calls'][0]['id'],'read1')
  self.assertIn('Reading the file.',messages[1]['content'])
 def test_parallel_calls_and_reasoning_stay_in_the_same_turn(self):
  request={'input':[{'role':'user','content':'Inspect both files.'},{'type':'reasoning','summary':[{'text':'Inspect both inputs first.'}]},{'type':'function_call','call_id':'a','name':'Read','arguments':'{}'},{'role':'assistant','content':'Inspecting inputs.'},{'type':'function_call','call_id':'b','name':'Read','arguments':'{}'},{'type':'function_call_output','call_id':'a','output':'one'},{'type':'function_call_output','call_id':'b','output':'two'},{'type':'function_call','call_id':'c','name':'Write','arguments':'{}'}]}
  messages=chat_request(request)['messages']
  self.assertEqual([m['role'] for m in messages],['user','assistant','tool','tool','assistant'])
  self.assertEqual([c['id'] for c in messages[1]['tool_calls']],['a','b'])
  self.assertEqual(messages[1]['reasoning_content'],'Inspect both inputs first.')
  self.assertEqual(messages[-1]['tool_calls'][0]['id'],'c')
 def test_flattened_litellm_thinking_restored_from_returned_reply(self):
  request={'input':[{'role':'user','content':'Read then write.'},{'type':'function_call','call_id':'read1','name':'Read','arguments':'{"file_path":"/app/input.txt"}'},{'role':'assistant','content':[{'type':'output_text','text':'Think about the input.'},{'type':'output_text','text':'Reading now.'}]},{'type':'function_call_output','call_id':'read1','output':'data'}]}
  history={'read1':{'reasoning_content':'Think about the input.','content':'Reading now.'}}
  messages=chat_request(request,assistant_history=history)['messages']
  self.assertEqual([m['role'] for m in messages],['user','assistant','tool'])
  self.assertEqual(messages[1]['reasoning_content'],'Think about the input.')
  self.assertEqual(messages[1]['content'],'Reading now.')
  self.assertEqual(json.loads(messages[1]['tool_calls'][0]['function']['arguments']),{'file_path':'/app/input.txt'})
 def test_history_and_failure_window(self):
  request={'instructions':'system instructions','input':[{'role':'user','content':[{'type':'input_text','text':'Run test.'}]},{'type':'function_call','call_id':'c1','name':'Bash','arguments':'{"command":"false"}'},{'type':'function_call_output','call_id':'c1','output':'Exit code: 1\nfailed'}]}
  out=chat_request(request);self.assertEqual(out['messages'][0]['content'],'system instructions');self.assertEqual(out['messages'][2]['tool_calls'][0]['id'],'c1');self.assertTrue(tool_error(out['messages']))
  out['messages'].append(dict(role='assistant',content='recovery'));self.assertFalse(tool_error(out['messages']))
 def test_image_tool_output(self):
  result=chat_request({'input':[{'type':'function_call_output','call_id':'c','output':[{'type':'input_text','text':'image'},{'type':'input_image','image_url':'data:image/png;base64,AAAA'}]}]})
  self.assertEqual(result['messages'][0]['role'],'tool');self.assertEqual(result['messages'][1]['content'][0]['type'],'image_url')
 def test_claude_wire_exit_codes_trigger_only_the_next_reply(self):
  for output in ['Exit code 100\nReading package lists...\nE: Unable to lock directory /var/lib/apt/lists/',
                 'Exit code 1\nThe virtual environment was not created successfully because ensurepip is not available.',
                 'Exit code 143','Exit code: 1']:
   request={'input':[{'role':'assistant','content':'Run command.'},
              {'type':'function_call_output','call_id':'bash1','output':output}]}
   messages=chat_request(request)['messages']
   with self.subTest(output=output):
    self.assertTrue(tool_error(messages))
    messages.extend([{'role':'assistant','content':'Recovery reply.'},{'role':'tool','content':'Exit code 0\nOK'}])
    self.assertFalse(tool_error(messages))
  self.assertFalse(tool_error([{'role':'tool','content':'Exit code 0\nOK'}]))
  self.assertFalse(tool_error([{'role':'user','content':'Explain Exit code 1.'}]))
 def test_stream(self):
  chat={'model':'Qwen/Qwen3.5-35B-A3B','choices':[{'finish_reason':'tool_calls','message':{'content':None,'reasoning_content':'think','tool_calls':[{'id':'call_1','function':{'name':'Bash','arguments':'{"command":"true"}'}}]}}], 'usage':{'prompt_tokens':10,'completion_tokens':20,'total_tokens':30,'completion_tokens_details':{'reasoning_tokens':5}}}
  out=response_object(chat,{})
  async def collect():return [json.loads(s.split('data: ',1)[1]) async for s in stream(out)]
  events=asyncio.run(collect());self.assertEqual(events[0]['type'],'response.created');self.assertEqual(events[-1]['type'],'response.completed');self.assertEqual(events[-1]['response']['output'][-1]['call_id'],'call_1');self.assertTrue(any(e['type']=='response.function_call_arguments.delta' for e in events))
if __name__=='__main__':unittest.main()
