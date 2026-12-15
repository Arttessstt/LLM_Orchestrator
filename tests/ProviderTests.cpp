#include "CloudProvider.hpp"
#include "httplib.h"
#include "json.hpp"
#include <chrono>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

using json = nlohmann::json;
using namespace llm_core;
using llm_providers::CloudProvider;
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
class Server {
public:
    Server(std::string response, bool sse = false, bool truncate = false, int status = 200)
        : response_(std::move(response)), sse_(sse), truncate_(truncate), status_(status) {
        server_.Post(".*", [this](const httplib::Request& req, httplib::Response& res) {
            std::lock_guard lock(mutex_);
            ++requests_;
            body_ = req.body; path_ = req.path; authorization_ = req.get_header_value("Authorization");
            res.set_header("Connection", "close");
            res.status = status_;
            if (!sse_ || status_ != 200) { res.set_content(response_, "application/json"); return; }
            if (truncate_) {
                res.set_content_provider(response_.size() + 20, "text/event-stream", [this](size_t, size_t, httplib::DataSink& sink) {
                    sink.write(response_.data(), response_.size()); return false;
                });
            } else {
                res.set_content(response_, "text/event-stream");
            }
        });
        port_ = server_.bind_to_any_port("127.0.0.1");
        if (port_ <= 0) throw std::runtime_error("bind failed");
        worker_ = std::thread([this] { server_.listen_after_bind(); });
        server_.wait_until_ready();
    }
    ~Server() { server_.stop(); worker_.join(); }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_) + "/v1"; }
    json body() { std::lock_guard lock(mutex_); return json::parse(body_); }
    int requests() { std::lock_guard lock(mutex_); return requests_; }
    std::string path() { std::lock_guard lock(mutex_); return path_; }
    std::string authorization() { std::lock_guard lock(mutex_); return authorization_; }
private:
    httplib::Server server_;
    std::thread worker_;
    std::mutex mutex_;
    std::string response_, body_, path_, authorization_;
    bool sse_, truncate_;
    int status_;
    int port_ = 0, requests_ = 0;
};
std::string event(std::string payload) { return "data: " + payload + "\r\n\r\n"; }
void generate_contract() {
    Server server(R"({"model":"test-model","choices":[{"message":{"role":"assistant","content":"answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2}})");
    CloudProvider client({"test-key",server.url()+"/custom/v1/","test-model"});
    const auto response=client.generate({{Role::System,"system"},{Role::User,"question"}});
    require(response.ok() && response.text=="answer" && response.model_name=="test-model" && response.prompt_tokens==3,"generate result");
    require(server.requests()==1,"generate sent more than one request");
    const auto body=server.body();
    require(server.path()=="/v1/custom/v1/chat/completions" && server.authorization()=="Bearer test-key","custom API path or authorization");
    require(body.size()==2 && body.at("model")=="test-model" && body.at("messages").size()==2,"generate request fields");
    require(body.at("messages")[0]==json{{"role","system"},{"content","system"}} &&
            body.at("messages")[1]==json{{"role","user"},{"content","question"}},"message wire shape");
}
void length_and_null_finish() {
    Server server(R"({"choices":[{"message":{"role":"assistant","content":"partial"},"finish_reason":"length"}]})");
    CloudProvider client({"",server.url(),"model"});
    const auto response=client.generate({{Role::User,"q"}});
    require(!response.ok() && response.error->code==ErrorCode::LengthLimit && response.text=="partial","generate length result");
    Server empty_length(R"({"choices":[{"message":{"role":"assistant","content":null},"finish_reason":"length"}]})");
    CloudProvider empty_client({"",empty_length.url(),"model"});
    const auto empty=empty_client.generate({{Role::User,"q"}});
    require(!empty.ok() && empty.error->code==ErrorCode::LengthLimit && empty.text.empty(),"empty length result");
    Server null_finish(R"({"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":null}]})");
    CloudProvider null_client({"",null_finish.url(),"model"});
    require(null_client.generate({{Role::User,"q"}}).ok(),"null finish_reason remains accepted");
}
void stream_contract() {
    const auto body=event(R"({"model":"stream-model","choices":[{"delta":{"content":"hello "},"finish_reason":null}]})")+
                    event(R"({"choices":[{"delta":{"content":"world"},"finish_reason":"stop"}]})")+
                    event(R"({"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2}})")+event("[DONE]");
    Server server(body,true);
    CloudProvider client({"",server.url(),"model"});
    std::string chunks;
    const auto response=client.stream({{Role::User,"q"}},[&](const std::string& part){chunks+=part;});
    require(response.ok() && chunks=="hello world" && response.text==chunks && response.prompt_tokens==4 && response.completion_tokens==2,"stream text/usage accumulation");
    require(server.requests()==1,"stream sent more than one request");
    const auto request=server.body();
    require(request.size()==3 && request.at("stream")==true && request.at("model")=="model" && request.at("messages").size()==1,"stream request fields");
    require(request.at("messages")[0].size()==2,"stream message fields");
    Server failed_event(event(R"({"error":{"message":"stream error"}})"),true);
    CloudProvider failed_client({"",failed_event.url(),"model"});
    const auto failed=failed_client.stream({{Role::User,"q"}},[](const std::string&){});
    require(!failed.ok() && failed.error->code==ErrorCode::InvalidResponse,"SSE error event accepted");
    require(failed.error->message=="stream error","SSE error detail lost");
    const auto role_after_finish=event(R"({"choices":[{"delta":{},"finish_reason":"stop"}]})")+
        event(R"({"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]})")+event("[DONE]");
    Server role_server(role_after_finish,true);
    CloudProvider role_client({"",role_server.url(),"model"});
    const auto role_result=role_client.stream({{Role::User,"q"}},[](const std::string&){});
    require(!role_result.ok() && role_result.error->code==ErrorCode::InvalidResponse,
            "SSE role after finish_reason accepted");
}
void protocol_errors() {
    for (const auto& malformed : {std::string("not-json"), std::string(R"({"choices":[]})"),
                                  std::string(R"({"choices":[{"message":{"role":"assistant","content":3}}]})"),
                                  std::string(R"({"choices":[{"message":{"role":"assistant","content":"x"},"finish_reason":"tool_calls"}]})")}) {
        Server server(malformed);
        CloudProvider client({"",server.url(),"model"});
        const auto result=client.generate({{Role::User,"q"}});
        require(!result.ok() && result.error->code==ErrorCode::InvalidResponse,"invalid response accepted");
    }
    for (const int status : {401,429,500,503}) {
        Server server(R"({"error":{"message":"detail"}})",false,false,status);
        CloudProvider client({"",server.url(),"model"});
        const auto result=client.generate({{Role::User,"q"}});
        require(!result.ok() && result.error->code==ErrorCode::Http && result.error->http_status==status &&
                result.error->message.find("detail")!=std::string::npos,"HTTP diagnostics lost");
        require(server.requests()==1,"failed generate retried the request");
        Server stream_server(R"({"error":{"message":"detail"}})",true,false,status);
        CloudProvider stream_client({"",stream_server.url(),"model"});
        int chunks=0;
        const auto stream_result=stream_client.stream({{Role::User,"q"}},[&](const std::string&){++chunks;});
        require(!stream_result.ok() && stream_result.error->code==ErrorCode::Http &&
                stream_result.error->http_status==status && chunks==0,"stream HTTP error or callback handling failed");
        require(stream_server.requests()==1,"failed stream retried the request");
    }
}
void stream_length_and_disconnect() {
    const auto length=event(R"({"choices":[{"delta":{"content":"cut"},"finish_reason":"length"}]})");
    Server limited(length,true);
    CloudProvider client({"",limited.url(),"model"});
    std::string chunks;
    const auto response=client.stream({{Role::User,"q"}},[&](const std::string& part){chunks+=part;});
    require(!response.ok() && response.error->code==ErrorCode::LengthLimit && response.text=="cut" && chunks=="cut","stream length result");
    const auto first=event(R"({"choices":[{"delta":{"content":"partial"},"finish_reason":null}]})");
    Server broken(first,true,true);
    CloudProvider broken_client({"",broken.url(),"model"});
    std::string partial;
    const auto broken_response=broken_client.stream({{Role::User,"q"}},[&](const std::string& part){partial+=part;});
    require(!broken_response.ok() && broken_response.text=="partial" && partial=="partial","disconnect preserves received text");
}
}
int main(int argc, char* argv[]) {
    try {
        const std::string group = argc == 2 ? argv[1] : "all";
        if (group == "wire" || group == "all") { generate_contract(); length_and_null_finish(); }
        if (group == "protocol" || group == "all") protocol_errors();
        if (group == "network" || group == "all") {
            CloudProvider unavailable({"","http://127.0.0.1:1/v1","model"});
            const auto offline=unavailable.generate({{Role::User,"q"}});
            require(!offline.ok() && offline.error->code==ErrorCode::Network,"network failure not reported");
            const auto offline_stream=unavailable.stream({{Role::User,"q"}},[](const std::string&){});
            require(!offline_stream.ok() && offline_stream.error->code==ErrorCode::Network,"stream network failure not reported");
        }
        if (group == "stream" || group == "all") { stream_contract(); stream_length_and_disconnect(); }
        std::cout << group << " provider tests passed\n"; return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
