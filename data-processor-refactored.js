/**
 * Refactored data processing module with clear separation of concerns
 *
 * Improvements:
 * - Single Responsibility Principle: Each function has one clear purpose
 * - Reduced nesting: Flat, readable code using early returns
 * - No code duplication: Transform logic defined once
 * - Easy to test: Each function can be tested independently
 * - Better naming: Clear, descriptive function and variable names
 */

// ============================================================================
// VALIDATION
// ============================================================================

/**
 * Validates that a user object has all required fields
 */
function hasRequiredFields(user) {
  return Boolean(user?.name && user?.email && user?.age);
}

/**
 * Validates email format using regex
 */
function isValidEmail(email) {
  const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
  return emailRegex.test(email);
}

/**
 * Validates that age is within acceptable range
 */
function isValidAge(age) {
  return age >= 18 && age <= 120;
}

/**
 * Validates a complete user object
 */
function isValidUser(user) {
  if (!hasRequiredFields(user)) return false;
  if (!isValidEmail(user.email)) return false;
  if (!isValidAge(user.age)) return false;
  return true;
}

// ============================================================================
// FILTERING
// ============================================================================

/**
 * Checks if user matches department filter
 */
function matchesDepartment(user, departmentFilter) {
  if (!departmentFilter) return true;
  return user.department === departmentFilter;
}

/**
 * Checks if user matches status filter
 */
function matchesStatus(user, statusFilter) {
  if (!statusFilter) return true;
  return user.status === statusFilter;
}

/**
 * Checks if user meets minimum salary requirement
 */
function meetsMinimumSalary(user, minSalary) {
  if (!minSalary) return true;
  return (user.salary || 0) >= minSalary;
}

/**
 * Checks if user passes all specified filters
 */
function passesFilters(user, filters) {
  if (!filters) return true;

  return (
    matchesDepartment(user, filters.department) &&
    matchesStatus(user, filters.status) &&
    meetsMinimumSalary(user, filters.minSalary)
  );
}

// ============================================================================
// TRANSFORMATION
// ============================================================================

/**
 * Transforms raw user data into standardized format
 */
function transformUser(user) {
  return {
    id: user.id,
    fullName: user.name.trim().toUpperCase(),
    email: user.email.toLowerCase(),
    age: user.age,
    department: user.department || 'UNKNOWN',
    salary: user.salary || 0,
    status: user.status || 'inactive',
    processedAt: new Date().toISOString()
  };
}

// ============================================================================
// METRICS
// ============================================================================

/**
 * Calculates salary metrics for a list of users
 */
function calculateSalaryMetrics(users) {
  if (users.length === 0) {
    return null;
  }

  const totalSalary = users.reduce((sum, user) => sum + user.salary, 0);

  return {
    totalSalary,
    averageSalary: totalSalary / users.length,
    processedCount: users.length
  };
}

// ============================================================================
// MAIN PROCESSING FUNCTION
// ============================================================================

/**
 * Processes user data with validation, filtering, and transformation
 *
 * @param {Array} data - Array of user objects to process
 * @param {Object} options - Processing options
 * @param {Object} options.filters - Filtering criteria
 * @param {string} options.filters.department - Filter by department
 * @param {string} options.filters.status - Filter by status
 * @param {number} options.filters.minSalary - Minimum salary threshold
 * @param {boolean} options.calculateMetrics - Whether to calculate metrics
 * @returns {Object} Processed data with count and optional metrics
 */
function processUserData(data, options = {}) {
  // Early return for empty/invalid input
  if (!Array.isArray(data) || data.length === 0) {
    return {
      data: [],
      count: 0
    };
  }

  // Process users through validation, filtering, and transformation pipeline
  const processedUsers = data
    .filter(isValidUser)
    .filter(user => passesFilters(user, options.filters))
    .map(transformUser);

  // Build base response
  const response = {
    data: processedUsers,
    count: processedUsers.length
  };

  // Add metrics if requested
  if (options.calculateMetrics) {
    const metrics = calculateSalaryMetrics(processedUsers);
    if (metrics) {
      response.metrics = metrics;
    }
  }

  return response;
}

// ============================================================================
// EXAMPLE USAGE
// ============================================================================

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

// ============================================================================
// EXPORTS
// ============================================================================

module.exports = {
  processUserData,
  // Export utility functions for testing
  isValidUser,
  passesFilters,
  transformUser,
  calculateSalaryMetrics
};
