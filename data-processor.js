/**
 * Complex data processing function that needs refactoring
 * This function has multiple issues:
 * - Too many responsibilities
 * - Deep nesting
 * - Poor variable names
 * - Mixed concerns (validation, transformation, filtering, aggregation)
 */

function processUserData(data, options) {
  const results = [];
  let total = 0;
  let count = 0;

  if (data && data.length > 0) {
    for (let i = 0; i < data.length; i++) {
      const item = data[i];

      if (item) {
        // Validate user data
        if (item.name && item.email && item.age) {
          // Check email format
          const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
          if (emailRegex.test(item.email)) {
            // Age validation
            if (item.age >= 18 && item.age <= 120) {
              // Apply filters
              if (options && options.filters) {
                let shouldInclude = true;

                // Department filter
                if (options.filters.department) {
                  if (item.department !== options.filters.department) {
                    shouldInclude = false;
                  }
                }

                // Status filter
                if (options.filters.status && shouldInclude) {
                  if (item.status !== options.filters.status) {
                    shouldInclude = false;
                  }
                }

                // Salary filter
                if (options.filters.minSalary && shouldInclude) {
                  if (item.salary < options.filters.minSalary) {
                    shouldInclude = false;
                  }
                }

                if (shouldInclude) {
                  // Transform data
                  const transformed = {
                    id: item.id,
                    fullName: item.name.trim().toUpperCase(),
                    email: item.email.toLowerCase(),
                    age: item.age,
                    department: item.department || 'UNKNOWN',
                    salary: item.salary || 0,
                    status: item.status || 'inactive',
                    processedAt: new Date().toISOString()
                  };

                  // Calculate metrics
                  if (options && options.calculateMetrics) {
                    total += transformed.salary;
                    count++;
                  }

                  results.push(transformed);
                }
              } else {
                // No filters, just transform
                const transformed = {
                  id: item.id,
                  fullName: item.name.trim().toUpperCase(),
                  email: item.email.toLowerCase(),
                  age: item.age,
                  department: item.department || 'UNKNOWN',
                  salary: item.salary || 0,
                  status: item.status || 'inactive',
                  processedAt: new Date().toISOString()
                };

                if (options && options.calculateMetrics) {
                  total += transformed.salary;
                  count++;
                }

                results.push(transformed);
              }
            }
          }
        }
      }
    }
  }

  // Build response
  const response = {
    data: results,
    count: results.length
  };

  if (options && options.calculateMetrics && count > 0) {
    response.metrics = {
      totalSalary: total,
      averageSalary: total / count,
      processedCount: count
    };
  }

  return response;
}

// Example usage
const sampleData = [
  { id: 1, name: '  John Doe  ', email: 'JOHN@EXAMPLE.COM', age: 30, department: 'Engineering', salary: 75000, status: 'active' },
  { id: 2, name: 'Jane Smith', email: 'jane@example.com', age: 25, department: 'Marketing', salary: 65000, status: 'active' },
  { id: 3, name: 'Bob Wilson', email: 'invalid-email', age: 35, department: 'Engineering', salary: 85000, status: 'active' },
  { id: 4, name: 'Alice Brown', email: 'alice@example.com', age: 16, department: 'HR', salary: 55000, status: 'inactive' }
];

const options = {
  filters: {
    department: 'Engineering',
    status: 'active',
    minSalary: 50000
  },
  calculateMetrics: true
};

console.log(JSON.stringify(processUserData(sampleData, options), null, 2));

module.exports = { processUserData };
