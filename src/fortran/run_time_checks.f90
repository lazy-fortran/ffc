! Reports of mistakes that the running program looks for, with the options of gfortran such as -fcheck=bounds. The caller writes the
! condition and opens a block for it. Then open_report, parts of the message, close_report, the three numbers of the message with the
! last one first, and stop_with_report.
module run_time_checks
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to, put_text, put_decimal
  use names, only: enter_text
  use fortran_tokens, only: spelling, token, statement, statement_of
  use messages, only: put_origin, has_rule
  use tree, only: node, e_name, e_member, e_element, e_part, e_substring, e_parentheses, e_images
  use symbols, only: symbol
  use ir, only: t_none, t_i64, o_address, o_constant, o_call
  use ir_writer, only: add, load_local
  use fortran_layout, only: new_name
  use data_image, only: open_image, put_byte_in_image, write_image
  implicit none
  private
  public :: is_checked_for, open_report, add_report, add_designator, add_marked_number, close_report, stop_with_report, &
            stop_with_numbers, &
            stop_without_numbers, add_name

  type(buffer) :: report
  integer :: n_fail_check = 0

contains

  function is_checked_for(t, rule) result(answer)    ! the option counts in the file of the token t
    integer, intent(in) :: t, rule
    logical :: answer
    answer = has_rule((token(t)%place), rule)
  end function is_checked_for

  subroutine open_report(t)
    integer, intent(in) :: t
    call open_buffer(report, 200)
    call put_origin(report, token(statement(statement_of(t))%first)%place)
    call put_byte_to(report, 10)
    call put_text(report, 'Fortran runtime error: ')
  end subroutine open_report

  subroutine add_report(text)
    character(len=*), intent(in) :: text
    call put_text(report, text)
  end subroutine add_report

  subroutine add_marked_number(k)                    ! k = 1, 2, 3: the numbers, 4: which bound the first one does not keep
    integer, intent(in) :: k
    call put_byte_to(report, k)
  end subroutine add_marked_number

  recursive subroutine add_designator(n)             ! a%b
    integer, intent(in) :: n
    integer :: word
    word = 0
    select case (node(n)%kind)
    case (e_element, e_part, e_substring, e_parentheses, e_images)
      call add_designator(node(n)%child)
      return
    case (e_member)
      call add_designator(node(n)%child)
      call put_text(report, '%')
      if (node(n)%symbol > 0) word = symbol(node(n)%symbol)%name
    case (e_name)
      if (node(n)%symbol > 0) word = symbol(node(n)%symbol)%name
    end select
    if (word > 0) call add_name(word)
  end subroutine add_designator

  subroutine add_name(word)
    integer, intent(in) :: word
    integer :: i
    do i = spelling%first(word), spelling%first(word + 1) - 1
      call put_byte_to(report, ichar(spelling%text%c(i)))
    end do
  end subroutine add_name

  subroutine close_report()                          ! its address and length on the stack
    integer :: name, i
    call new_name(name)
    call open_image()
    do i = 1, report%length
      call put_byte_in_image(i - 1, ichar(report%c(i)))
    end do
    call write_image(name, int(report%length, int64), 1)
    call add(o_address, t_none, name, 0_int64)
    call add(o_constant, t_i64, 0, int(report%length, int64))
  end subroutine close_report

  subroutine stop_with_report()
    if (n_fail_check == 0) call enter_text(spelling, 'fortrt_stop.fail_check', n_fail_check)
    call add(o_call, t_none, n_fail_check, 5_int64)
  end subroutine stop_with_report

  subroutine stop_with_numbers(first, second)        ! places of two numbers, i64
    integer(int64), intent(in) :: first, second
    call close_report()
    call add(o_constant, t_i64, 0, 0_int64)
    call load_local(second, t_i64)
    call load_local(first, t_i64)
    call stop_with_report()
  end subroutine stop_with_numbers

  subroutine stop_without_numbers()
    integer :: i
    call close_report()
    do i = 1, 3
      call add(o_constant, t_i64, 0, 0_int64)
    end do
    call stop_with_report()
  end subroutine stop_without_numbers

end module run_time_checks
