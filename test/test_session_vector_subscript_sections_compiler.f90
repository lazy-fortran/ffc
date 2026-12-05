! fo: dispatcher
module ffc_case_test_session_vector_subscript_sections_compiler
    implicit none
    private
    public :: case_test_session_vector_subscript_sections_compiler
    interface
        subroutine case_test_session_vector_subscript_sections_compiler()
        end subroutine case_test_session_vector_subscript_sections_compiler
    end interface
end module ffc_case_test_session_vector_subscript_sections_compiler

subroutine case_test_session_vector_subscript_sections_compiler()
    ! Vector subscripts as operands and assignment targets, sections mixing
    ! vectors and triplets, right-hand sides that read the target, and the
    ! conformance of operand shapes known at compile time (F2023 9.5.3.3.3,
    ! 10.1.5, 10.2.1.3).
    use ffc_test_support, only: expect_output_matches_gfortran, &
        expect_error_contains, scratch_path
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: operands = &
        'program vector_operands'//nl// &
        '  implicit none'//nl// &
        '  integer :: a1(3,3), a(4), v(2), i'//nl// &
        '  a1 = reshape([(i, i = 1, 9)], [3, 3])'//nl// &
        '  a = [1, 2, 3, 4]'//nl// &
        '  v = [3, 1]'//nl// &
        '  print *, a([3, 1]), a1([2, 1], 1) + 1, a1(3, [1, 2]) + a([4, 2])'//nl// &
        '  print *, sum(a([3, 1])), maxval(a1(2, v)), count(a([3, 1]) > 1)'//nl// &
        '  print *, a1([1, 3], [2, 3]), a1(v, :), sum(a1([3, 1], 2:3))'//nl// &
        '  print *, reshape([1, 2, 3, 4], [2, 2]) + 1'//nl// &
        'end program vector_operands'
    character(len=*), parameter :: targets = &
        'program vector_targets'//nl// &
        '  implicit none'//nl// &
        '  integer :: a1(3,3), a(4), b(4), v(2), i'//nl// &
        '  a1 = reshape([(i, i = 1, 9)], [3, 3])'//nl// &
        '  a = [1, 2, 3, 4]'//nl// &
        '  b = 0'//nl// &
        '  v = [2, 3]'//nl// &
        '  a1([1, 2], 1) = a1(1, [2, 3])'//nl// &
        '  a([4, 1]) = a([1, 4])'//nl// &
        '  b([4, 1]) = a1(2, [1, 3]) + a([2, 3])'//nl// &
        '  b(2:3) = a1([1, 3], 2)'//nl// &
        '  print *, a1, a, b'//nl// &
        '  a1([1, 2], [2, 3]) = a1([2, 1], [2, 3])'//nl// &
        '  a1(2:3, [1, 3]) = reshape([10, 20, 30, 40], [2, 2])'//nl// &
        '  a1([3, 1], 2:3) = -a1([3, 1], 2:3)'//nl// &
        '  print *, a1'//nl// &
        'end program vector_targets'
    character(len=*), parameter :: aliasing = &
        'program section_aliasing'//nl// &
        '  implicit none'//nl// &
        '  integer :: a1(3,3), a(4), i'//nl// &
        '  real :: v(6)'//nl// &
        '  a1 = reshape([(i, i = 1, 9)], [3, 3])'//nl// &
        '  a = [1, 2, 3, 4]'//nl// &
        '  v = [1.0, 3.0, 9.0, 27.0, 81.0, 243.0]'//nl// &
        '  a = a([3, 1, 2, 4])'//nl// &
        '  a1 = a1 * a1(1, 1) + a1(:, [3, 2, 1])'//nl// &
        '  v(2:5) = v(1:4) + v(3:6)'//nl// &
        '  print *, a, a1, v'//nl// &
        '  call dummy(a1)'//nl// &
        '  print *, a1'//nl// &
        'contains'//nl// &
        '  subroutine dummy(x)'//nl// &
        '    integer, intent(inout) :: x(0:, :)'//nl// &
        '    x(0, 1:2) = x(0, [2, 1]) - 1'//nl// &
        '    x([1, 2], [3, 1]) = 0'//nl// &
        '  end subroutine dummy'//nl// &
        'end program section_aliasing'
    character(len=*), parameter :: nonconformable = &
        'program nonconformable'//nl// &
        '  implicit none'//nl// &
        '  integer :: n'//nl// &
        '  real :: a(10)'//nl// &
        '  n = 0'//nl// &
        '  a = 1.0'//nl// &
        '  if (any(a(n+1:n+5) > [1.0, 2.0, 3.0])) stop 1'//nl// &
        'end program nonconformable'
    logical :: passed

    passed = expect_output_matches_gfortran(operands, 'vector_subscript_operands')
    if (.not. expect_output_matches_gfortran(targets, &
            'vector_subscript_targets')) passed = .false.
    if (.not. expect_output_matches_gfortran(aliasing, &
            'vector_subscript_aliasing')) passed = .false.
    if (.not. expect_error_contains(nonconformable, 'are not conformable', &
            scratch_path('ffc_vector_subscript_nonconformable'))) passed = .false.
    if (.not. passed) error stop 1
    print *, 'PASS: vector subscripts and general sections'
end subroutine case_test_session_vector_subscript_sections_compiler
