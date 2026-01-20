/**
 * Test to verify that the refactored version maintains the same behavior
 * as the original complex function
 */

const { processUserData: processOriginal } = require('./data-processor');
const { processUserData: processRefactored } = require('./data-processor-refactored');

// Test data
const testData = [
  { id: 1, name: '  John Doe  ', email: 'JOHN@EXAMPLE.COM', age: 30, department: 'Engineering', salary: 75000, status: 'active' },
  { id: 2, name: 'Jane Smith', email: 'jane@example.com', age: 25, department: 'Marketing', salary: 65000, status: 'active' },
  { id: 3, name: 'Bob Wilson', email: 'invalid-email', age: 35, department: 'Engineering', salary: 85000, status: 'active' },
  { id: 4, name: 'Alice Brown', email: 'alice@example.com', age: 16, department: 'HR', salary: 55000, status: 'inactive' },
  { id: 5, name: 'Charlie Chen', email: 'charlie@example.com', age: 28, department: 'Engineering', salary: 80000, status: 'active' }
];

// Test scenarios
const testScenarios = [
  {
    name: 'With filters and metrics',
    options: {
      filters: {
        department: 'Engineering',
        status: 'active',
        minSalary: 50000
      },
      calculateMetrics: true
    }
  },
  {
    name: 'Without filters, with metrics',
    options: {
      calculateMetrics: true
    }
  },
  {
    name: 'With filters, without metrics',
    options: {
      filters: {
        status: 'active'
      }
    }
  },
  {
    name: 'No options',
    options: {}
  },
  {
    name: 'Empty data array',
    data: [],
    options: {
      calculateMetrics: true
    }
  },
  {
    name: 'Only invalid users',
    data: [
      { id: 1, name: 'Invalid', email: 'bad-email', age: 30 },
      { id: 2, name: 'Too Young', email: 'young@example.com', age: 15 }
    ],
    options: {
      calculateMetrics: true
    }
  }
];

// Helper function to compare results
function compareResults(result1, result2, scenarioName) {
  const json1 = JSON.stringify(result1, null, 2);
  const json2 = JSON.stringify(result2, null, 2);

  if (json1 === json2) {
    console.log(`✓ PASS: ${scenarioName}`);
    return true;
  } else {
    console.log(`✗ FAIL: ${scenarioName}`);
    console.log('Original:', json1);
    console.log('Refactored:', json2);
    return false;
  }
}

// Run tests
console.log('='.repeat(60));
console.log('Testing: Original vs Refactored Implementation');
console.log('='.repeat(60));
console.log();

let passCount = 0;
let failCount = 0;

testScenarios.forEach(scenario => {
  const data = scenario.data || testData;
  const resultOriginal = processOriginal(data, scenario.options);
  const resultRefactored = processRefactored(data, scenario.options);

  if (compareResults(resultOriginal, resultRefactored, scenario.name)) {
    passCount++;
  } else {
    failCount++;
  }
});

console.log();
console.log('='.repeat(60));
console.log(`Results: ${passCount} passed, ${failCount} failed`);
console.log('='.repeat(60));

if (failCount === 0) {
  console.log('✓ All tests passed! Refactoring maintains identical behavior.');
  process.exit(0);
} else {
  console.log('✗ Some tests failed. Behavior differs between versions.');
  process.exit(1);
}
