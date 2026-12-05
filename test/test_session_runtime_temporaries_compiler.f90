! fo: dispatcher
module ffc_case_test_session_runtime_temporaries_compiler
    implicit none
    private
    public :: case_test_session_runtime_temporaries_compiler
    interface
        subroutine case_test_session_runtime_temporaries_compiler()
        end subroutine case_test_session_runtime_temporaries_compiler
    end interface
end module ffc_case_test_session_runtime_temporaries_compiler

subroutine case_test_session_runtime_temporaries_compiler()
    ! Array expressions whose shape is known only at run time (allocatable
    ! operands, pointer and allocatable sections) feed COUNT, ANY, ALL, SIZE,
    ! SUM and PRINT through heap temporaries freed after the statement.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: sections = &
        'program rt2'//nl// &
        '    implicit none'//nl// &
        '    integer, allocatable :: a(:)'//nl// &
        '    real, allocatable :: x(:,:)'//nl// &
        '    integer, target :: t(8)'//nl// &
        '    integer, pointer :: p(:)'//nl// &
        '    integer :: n'//nl// &
        '    n = command_argument_count() + 6'//nl// &
        '    allocate(a(n), x(2, n))'//nl// &
        '    a = [1, 2, 3, 4, 5, 6]'//nl// &
        '    x = 1.5'//nl// &
        '    t = [1, 2, 3, 4, 5, 6, 7, 8]'//nl// &
        '    p => t'//nl// &
        '    print *, count(a > 2), any(a + 1 > 6), all(x > 1.0), count(x * 2.0 > 2.9)'//nl// &
        '    print *, any(p(1:3) > 2), count(p(2:7:2) > 3)'//nl// &
        '    print *, size(a + 1), sum(a * 2)'//nl// &
        '    print *, a + 10'//nl// &
        '    print *, x(1, :) + 0.5'//nl// &
        'end program'
    character(len=*), parameter :: real_mask = &
        'program w'//nl// &
        '  type t'//nl// &
        '    integer :: i'//nl// &
        '    real :: x'//nl// &
        '  end type'//nl// &
        '  type(t), target :: t1(0:3)'//nl// &
        '  real :: source(4) = [10., 20., 30., 40.]'//nl// &
        '  t1%x = source'//nl// &
        '  if (any(t1%x .ne. source)) stop 2'//nl// &
        '  print *, ''ok'''//nl// &
        'end program'
    logical :: passed

    passed = expect_output_matches_gfortran(sections, 'runtime_temporaries_sections')
    if (.not. expect_output_matches_gfortran(real_mask, &
            'runtime_temporaries_real_mask')) passed = .false.
    if (.not. passed) error stop 1
    print *, 'PASS: run-time shaped array expressions'
end subroutine case_test_session_runtime_temporaries_compiler
