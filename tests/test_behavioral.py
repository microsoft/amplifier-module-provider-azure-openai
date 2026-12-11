"""Behavioral tests for azure_openai provider.

Inherits authoritative tests from amplifier-core.
"""

from amplifier_core.validation.behavioral import ProviderBehaviorTests
import pytest


class TestAzureOpenaiProviderBehavior(ProviderBehaviorTests):
    """Run standard provider behavioral tests for azure_openai.

    All tests from ProviderBehaviorTests run automatically.
    Add module-specific tests below if needed.
    """

    @pytest.fixture
    def provider_module(self, provider_module):
        """The generic contract needs a configured deployment, not enumeration.

        Keep the Core-mounted provider and its checks, but supply the inventory
        Azure requires. Dedicated model-listing tests cover unavailable listing
        when no deployment is configured.
        """
        provider_module._init_deployment_listing(
            {"deployments": ["offline-contract-deployment"]}
        )
        return provider_module
