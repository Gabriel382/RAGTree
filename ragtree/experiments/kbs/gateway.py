"""LiteLLM adapter with actual provider usage and per-call tracing."""
from __future__ import annotations
import os
import time
from typing import Any, Sequence, Dict
from ragtree.services.llm.mock_client import BaseLLMClient
from .runtime import trace_call, trace_event

class LiteLLMClient(BaseLLMClient):
    def __init__(self, chat_model=None, embed_model=None):
        self.chat_model = chat_model or os.environ.get('KBS_MODEL','openai/gpt-oss-20b')
        self.embed_model = embed_model

    def chat(self, messages: Sequence[Dict[str,str]], **kwargs: Any) -> str:
        try:
            import litellm
        except ImportError as exc:
            raise RuntimeError('Install KBS dependencies: pip install -r requirements-kbs.txt') from exc
        model = self.chat_model
        data = dict(kwargs)
        # Preserve journal generation settings through configuration, not hardcoded API overrides.
        data.setdefault('temperature',float(os.environ.get('KBS_TEMPERATURE','0')))
        data.setdefault('max_tokens',int(os.environ.get('KBS_MAX_TOKENS','1024')))
        data.setdefault('timeout',int(os.environ.get('KBS_LLM_TIMEOUT','240')))
        data.setdefault('num_retries',int(os.environ.get('KBS_API_RETRIES','2')))
        if os.environ.get('KBS_REASONING_EFFORT'):
            data.setdefault('reasoning_effort',os.environ['KBS_REASONING_EFFORT'])
        if os.environ.get('KBS_LITELLM_API_BASE'):
            data['api_base'] = os.environ['KBS_LITELLM_API_BASE']
        if os.environ.get('KBS_LITELLM_API_KEY'):
            data['api_key'] = os.environ['KBS_LITELLM_API_KEY']
        evidence_budget = os.environ.get('KBS_EVIDENCE_BUDGET_TOKENS')
        if evidence_budget:
            from .context_budget import enforce_external_evidence_budget
            method = os.environ.get('KBS_METHOD','')
            def token_counter(text):
                # Provider/model tokenizer if LiteLLM supports it. Never apply
                # a naive character cutoff masquerading as a token budget.
                return max(0,litellm.token_counter(model=model, messages=[{'role':'user','content':text}]) - litellm.token_counter(model=model,messages=[{'role':'user','content':''}]))
            messages,measure = enforce_external_evidence_budget(list(messages),method,int(evidence_budget),token_counter)
            trace_event('matched_external_evidence',measure)
        # Controlled KBS provider routing. The provider is configured in the
        # versioned protocol, propagated by execute_job, and saved in traces.
        route_provider = os.environ.get('KBS_OPENROUTER_PROVIDER', '').strip()
        if route_provider:
            if os.environ.get('KBS_PROTOCOL_MODE') != 'controlled_revision_v2':
                raise RuntimeError('KBS provider pin is only valid for controlled_revision_v2')
            if not str(model).startswith('openrouter/openai/gpt-oss-20b'):
                raise RuntimeError('KBS provider pin must not affect another model')
            extra_body = dict(data.get('extra_body') or {})
            if 'provider' in extra_body:
                raise RuntimeError('Conflicting OpenRouter provider configuration')
            extra_body['provider'] = {
                'only': [route_provider],
                'allow_fallbacks': False,
                'require_parameters': True,
            }
            data['extra_body'] = extra_body

        # An empty final answer after length termination can mean GPT-OSS used
        # its entire generation allowance in the reasoning channel. At most one
        # extra request is permitted, and only under a versioned KBS protocol.
        initial_cap = int(data['max_tokens'])
        fallback_enabled = (
            os.environ.get('KBS_PROTOCOL_MODE') == 'controlled_revision_v2'
            and os.environ.get('KBS_EMPTY_LENGTH_FALLBACK') == '1'
        )
        fallback_cap = int(os.environ.get('KBS_FALLBACK_MAX_TOKENS', '8192')) if fallback_enabled else initial_cap
        if fallback_enabled and fallback_cap <= initial_cap:
            raise ValueError('KBS fallback max_tokens must exceed initial max_tokens')

        for attempt in range(2 if fallback_enabled else 1):
            attempt_data = dict(data)
            attempt_data['max_tokens'] = initial_cap if attempt == 0 else fallback_cap
            request = {
                'model': model,
                'messages': list(messages),
                'parameters': {k: v for k, v in attempt_data.items() if k != 'api_key'},
                'kbs_generation_attempt': attempt + 1,
            }
            started = time.monotonic()
            payload = None
            recorded = False
            try:
                response = litellm.completion(model=model, messages=list(messages), **attempt_data)
                payload = response.model_dump() if hasattr(response, 'model_dump') else dict(response)
                hidden = getattr(response, '_hidden_params', {}) or {}
                if hidden.get('response_cost') is not None:
                    payload['kbs_litellm_reported_cost_usd'] = hidden['response_cost']
                choices = getattr(response, 'choices', [])
                choice = choices[0] if choices else None
                content = getattr(getattr(choice, 'message', None), 'content', None)
                if isinstance(content, str):
                    answer = content
                elif isinstance(content, list):
                    answer = '\n'.join(str(x.get('text', '')) for x in content if isinstance(x, dict))
                else:
                    answer = ''
                finish_reason = getattr(choice, 'finish_reason', None)
                if answer.strip():
                    trace_call(request, payload, time.monotonic() - started)
                    recorded = True
                    return answer

                usage = payload.get('usage') or {}
                details = usage.get('completion_tokens_details') or {}
                failure = ValueError(
                    'LLM returned no usable final-answer text: '
                    f'finish_reason={finish_reason!r}, '
                    f'completion_tokens={usage.get("completion_tokens")!r}, '
                    f'reasoning_tokens={details.get("reasoning_tokens")!r}, '
                    f'configured_max_tokens={attempt_data["max_tokens"]!r}'
                )
                # Preserve this billed but unsuccessful response exactly once.
                trace_call(request, payload, time.monotonic() - started, repr(failure))
                recorded = True
                should_retry = (attempt == 0 and fallback_enabled and finish_reason == 'length')
                if should_retry:
                    trace_event('generation_fallback', {
                        'reason': 'empty_final_answer_and_finish_length',
                        'initial_max_tokens': initial_cap,
                        'fallback_max_tokens': fallback_cap,
                        'max_extra_attempts': 1,
                    })
                    continue
                raise failure
            except Exception as exc:
                # Never miscount a returned response as two API calls, even if
                # the caller raises after detecting an empty final answer.
                if not recorded:
                    trace_call(request, payload, time.monotonic() - started, repr(exc))
                raise
        raise RuntimeError('KBS generation fallback exhausted unexpectedly')


    def embed(self,text: str):
        try:
            import litellm
        except ImportError as exc:
            raise RuntimeError('pip install -r requirements-kbs.txt') from exc
        if not self.embed_model:
            raise ValueError('No embedding model configured')
        result=litellm.embedding(model=self.embed_model,input=[text])
        return list(result.data[0]['embedding'])
