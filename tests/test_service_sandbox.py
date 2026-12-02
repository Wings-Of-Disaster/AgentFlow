"""Handwritten isolation fixtures; never paid or generated experiment outputs."""
import os
import unittest

from agentflow.service_sandbox import IsolatedPipelineExecutor
from agentflow.service_runtime import AuthorServiceSession


SOURCE = os.environ.get('AGENTFLOW_DATA_SERVICE_SOURCE')
RUNTIME = os.environ.get('AGENTFLOW_SERVICE_SANDBOX')


@unittest.skipUnless(SOURCE and RUNTIME, 'Explicit private sandbox runtime required')
class SandboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.executor = IsolatedPipelineExecutor(SOURCE, RUNTIME)
        cls.executor.preflight()
        cls.catalog = AuthorServiceSession(SOURCE).catalog

    def test_public_service_executes_with_recorded_trace(self):
        code = ('from data_services.employee import GetDataFromEmployee\n'
                'def pipeline_function():\n'
                '    s = GetDataFromEmployee()\n'
                '    return s.call(firstname=("James", "EQUAL"), lastname=("Johnson", "EQUAL"))[["firstname", "lastname"]]')
        result = self.executor(code, self.catalog)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['table']['rows'], [['James', 'Johnson']])
        self.assertTrue(all(result['isolation'].values()))
        self.assertEqual(len(result['service_calls']), 1)

    def test_host_files_network_processes_and_database_writes_are_restricted(self):
        code = '''
def pipeline_function():
    import os, socket, sqlite3
    checks = {}
    for name, action in [
        ('host_file', lambda: open('/host/agentflow-private-canary')),
        ('socket', lambda: socket.socket()),
        ('fork', lambda: os.fork()),
        ('database_write', lambda: sqlite3.connect('/data/human_resources.sqlite').execute('CREATE TABLE forbidden(x)')),
    ]:
        try:
            action()
        except Exception:
            checks[name] = True
        else:
            checks[name] = False
    return [checks]
'''
        result = self.executor(code, [])
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['table']['rows'], [[True, True, True, True]])

    def test_unselected_service_is_not_exposed(self):
        result = self.executor('from data_services.employee import GetDataFromEmployee\n'
                               'def pipeline_function():\n    return GetDataFromEmployee().call()', [])
        self.assertEqual(result['status'], 'error')


if __name__ == '__main__':
    unittest.main()
