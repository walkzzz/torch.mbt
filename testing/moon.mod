name = "walkzzz/torch.testing"

version = "0.1.0"

license = "Apache-2.0"

description = "MTorch external test suite driven by walkzzz/mtest: table-driven property tests over the public Tensor / ops / nn / optim API."

repository = "https://github.com/walkzzz/torch.mbt"

keywords = [ "moonbit", "testing", "mtest", "torch", "table-driven" ]

preferred_target = "native"

import {
  "walkzzz/torch@0.1.446",
  "walkzzz/mtest@0.1.91",
}
