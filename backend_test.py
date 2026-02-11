#!/usr/bin/env python3
"""
Backend API Testing for Arabic AI Legal Chatbot
Tests all API endpoints and functionality
"""

import requests
import sys
import json
from datetime import datetime
from typing import Dict, Any, Optional

class ChatbotAPITester:
    def __init__(self, base_url="https://chatbot-makeover-4.preview.emergentagent.com"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        self.tests_run = 0
        self.tests_passed = 0
        self.test_results = []
        self.conversation_id = None

    def log_test(self, name: str, success: bool, details: str = "", response_data: Any = None):
        """Log test result"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1
        
        result = {
            "test": name,
            "success": success,
            "details": details,
            "response_data": response_data,
            "timestamp": datetime.now().isoformat()
        }
        self.test_results.append(result)
        
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} - {name}")
        if details:
            print(f"    Details: {details}")
        if not success and response_data:
            print(f"    Response: {response_data}")

    def make_request(self, method: str, endpoint: str, data: Optional[Dict] = None, 
                    files: Optional[Dict] = None, expected_status: int = 200) -> tuple:
        """Make HTTP request and return success status and response"""
        url = f"{self.api_url}/{endpoint.lstrip('/')}"
        headers = {'Content-Type': 'application/json'} if not files else {}
        
        try:
            if method.upper() == 'GET':
                response = requests.get(url, headers=headers, timeout=30)
            elif method.upper() == 'POST':
                if files:
                    response = requests.post(url, files=files, timeout=30)
                else:
                    response = requests.post(url, json=data, headers=headers, timeout=30)
            elif method.upper() == 'DELETE':
                response = requests.delete(url, headers=headers, timeout=30)
            elif method.upper() == 'PATCH':
                response = requests.patch(url, json=data, headers=headers, timeout=30)
            else:
                return False, {"error": f"Unsupported method: {method}"}

            success = response.status_code == expected_status
            try:
                response_data = response.json()
            except:
                response_data = {"status_code": response.status_code, "text": response.text[:200]}
            
            return success, response_data
        except Exception as e:
            return False, {"error": str(e)}

    def test_health_endpoint(self):
        """Test API health endpoint"""
        success, response = self.make_request('GET', '/health')
        if success:
            ai_loaded = response.get('ai_loaded', False)
            version = response.get('version', 'unknown')
            details = f"AI Loaded: {ai_loaded}, Version: {version}"
        else:
            details = f"Health check failed: {response}"
        
        self.log_test("Health Endpoint", success, details, response)
        return success

    def test_root_endpoint(self):
        """Test root API endpoint"""
        success, response = self.make_request('GET', '/')
        details = f"Message: {response.get('message', 'N/A')}" if success else str(response)
        self.log_test("Root Endpoint", success, details, response)
        return success

    def test_create_conversation(self):
        """Test creating a new conversation"""
        success, response = self.make_request('POST', '/conversations', expected_status=200)
        if success and 'id' in response:
            self.conversation_id = response['id']
            details = f"Created conversation ID: {self.conversation_id}"
        else:
            details = f"Failed to create conversation: {response}"
        
        self.log_test("Create Conversation", success, details, response)
        return success

    def test_get_conversations(self):
        """Test retrieving conversations list"""
        success, response = self.make_request('GET', '/conversations')
        if success:
            count = len(response) if isinstance(response, list) else 0
            details = f"Retrieved {count} conversations"
        else:
            details = f"Failed to get conversations: {response}"
        
        self.log_test("Get Conversations", success, details, response)
        return success

    def test_send_message(self):
        """Test sending a message to conversation"""
        if not self.conversation_id:
            self.log_test("Send Message", False, "No conversation ID available")
            return False

        message_data = {
            "conversation_id": self.conversation_id,
            "content": "مرحبا، أريد تحليل قضية قانونية",
            "content_type": "text"
        }
        
        success, response = self.make_request(
            'POST', 
            f'/conversations/{self.conversation_id}/messages', 
            data=message_data
        )
        
        if success and 'id' in response:
            details = f"Message sent successfully, ID: {response['id']}"
        else:
            details = f"Failed to send message: {response}"
        
        self.log_test("Send Message", success, details, response)
        return success

    def test_ai_chat_response(self):
        """Test AI chat response generation"""
        if not self.conversation_id:
            self.log_test("AI Chat Response", False, "No conversation ID available")
            return False

        chat_data = {
            "conversation_id": self.conversation_id,
            "content": "ما هي أنواع القضايا التي يمكنك تحليلها؟",
            "content_type": "text"
        }
        
        success, response = self.make_request('POST', '/chat', data=chat_data)
        
        if success and 'content' in response:
            content_length = len(response['content'])
            details = f"AI response generated, length: {content_length} chars"
        else:
            details = f"Failed to get AI response: {response}"
        
        self.log_test("AI Chat Response", success, details, response)
        return success

    def test_get_messages(self):
        """Test retrieving messages from conversation"""
        if not self.conversation_id:
            self.log_test("Get Messages", False, "No conversation ID available")
            return False

        success, response = self.make_request('GET', f'/conversations/{self.conversation_id}/messages')
        
        if success:
            count = len(response) if isinstance(response, list) else 0
            details = f"Retrieved {count} messages"
        else:
            details = f"Failed to get messages: {response}"
        
        self.log_test("Get Messages", success, details, response)
        return success

    def test_quick_replies(self):
        """Test quick replies endpoint"""
        success, response = self.make_request('GET', '/quick-replies')
        
        if success:
            count = len(response) if isinstance(response, list) else 0
            details = f"Retrieved {count} quick replies"
        else:
            details = f"Failed to get quick replies: {response}"
        
        self.log_test("Quick Replies", success, details, response)
        return success

    def test_file_upload_txt(self):
        """Test text file upload functionality"""
        # Create a test text file
        test_content = """
        هذه قضية قانونية تجريبية.
        المدعي: أحمد محمد
        المدعى عليه: شركة الخدمات
        موضوع الدعوى: مطالبة بتعويض مالي قدره 50000 ريال
        """
        
        files = {'file': ('test_case.txt', test_content, 'text/plain')}
        
        try:
            url = f"{self.api_url}/upload"
            response = requests.post(url, files=files, timeout=30)
            success = response.status_code == 200
            
            if success:
                response_data = response.json()
                text_length = response_data.get('length', 0)
                details = f"File uploaded successfully, extracted {text_length} characters"
            else:
                try:
                    response_data = response.json()
                except:
                    response_data = {"status_code": response.status_code, "text": response.text[:200]}
                details = f"Upload failed: {response_data}"
            
        except Exception as e:
            success = False
            response_data = {"error": str(e)}
            details = f"Upload error: {str(e)}"
        
        self.log_test("File Upload (TXT)", success, details, response_data)
        return success

    def test_analyze_text(self):
        """Test text analysis endpoint"""
        analysis_data = {
            "text": """
            قضية عمالية - المدعي: سالم أحمد ضد المدعى عليه: شركة البناء المحدودة
            موضوع الدعوى: مطالبة بمستحقات عمالية وتعويض عن فصل تعسفي
            المبلغ المطالب به: 75000 ريال سعودي
            تاريخ الفصل: 15/03/2024
            """
        }
        
        success, response = self.make_request('POST', '/analyze', data=analysis_data)
        
        if success and 'classification' in response:
            case_type = response['classification'].get('name_ar', 'غير محدد')
            confidence = response['classification'].get('confidence', 0)
            details = f"Analysis completed - Type: {case_type}, Confidence: {confidence:.2f}"
        else:
            details = f"Analysis failed: {response}"
        
        self.log_test("Text Analysis", success, details, response)
        return success

    def test_delete_conversation(self):
        """Test deleting a conversation"""
        if not self.conversation_id:
            self.log_test("Delete Conversation", False, "No conversation ID available")
            return False

        success, response = self.make_request('DELETE', f'/conversations/{self.conversation_id}')
        
        if success:
            details = f"Conversation {self.conversation_id} deleted successfully"
        else:
            details = f"Failed to delete conversation: {response}"
        
        self.log_test("Delete Conversation", success, details, response)
        return success

    def run_all_tests(self):
        """Run all API tests"""
        print("🚀 Starting Arabic AI Legal Chatbot API Tests")
        print(f"📡 Testing against: {self.base_url}")
        print("=" * 60)
        
        # Basic connectivity tests
        self.test_root_endpoint()
        self.test_health_endpoint()
        
        # Conversation management tests
        self.test_create_conversation()
        self.test_get_conversations()
        
        # Messaging tests
        self.test_send_message()
        self.test_ai_chat_response()
        self.test_get_messages()
        
        # Feature tests
        self.test_quick_replies()
        self.test_file_upload_txt()
        self.test_analyze_text()
        
        # Cleanup tests
        self.test_delete_conversation()
        
        # Print summary
        print("=" * 60)
        print(f"📊 Test Summary: {self.tests_passed}/{self.tests_run} tests passed")
        success_rate = (self.tests_passed / self.tests_run * 100) if self.tests_run > 0 else 0
        print(f"📈 Success Rate: {success_rate:.1f}%")
        
        if self.tests_passed == self.tests_run:
            print("🎉 All tests passed!")
            return 0
        else:
            print("⚠️  Some tests failed. Check details above.")
            return 1

    def get_failed_tests(self):
        """Get list of failed tests"""
        return [test for test in self.test_results if not test['success']]

def main():
    """Main test execution"""
    tester = ChatbotAPITester()
    exit_code = tester.run_all_tests()
    
    # Save detailed results
    with open('/app/backend_test_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            "summary": {
                "total_tests": tester.tests_run,
                "passed_tests": tester.tests_passed,
                "failed_tests": tester.tests_run - tester.tests_passed,
                "success_rate": (tester.tests_passed / tester.tests_run * 100) if tester.tests_run > 0 else 0
            },
            "failed_tests": tester.get_failed_tests(),
            "all_results": tester.test_results
        }, f, ensure_ascii=False, indent=2)
    
    return exit_code

if __name__ == "__main__":
    sys.exit(main())