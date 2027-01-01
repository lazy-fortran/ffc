!> What ffc changes in the messages of its tools before it shows them
module message_texts
  use driver_files, only: next_line, number_text
  implicit none
  private
  public :: without_stops, with_errors_marked, warnings_of_check, warnings_of_program

  character(len=*), parameter :: end_of_line = new_line('a'), digits = '0123456789'

contains

  function without_stops(messages) result(list)      ! the line that error stop leaves
    character(len=*), intent(in) :: messages
    character(len=:), allocatable :: list
    integer :: at, first, last
    list = ''
    at = 1
    do while (at > 0 .and. len(messages) > 0)
      call next_line(messages, at, first, last)
      if (messages(first:last) /= 'STOP 1') list = list//messages(first:last)//end_of_line
    end do
  end function without_stops

  function with_errors_marked(messages) result(list) ! NAME:LINE:COLUMN: text, or a part that the library does not have
    character(len=*), intent(in) :: messages
    character(len=:), allocatable :: list, line
    integer :: at, first, last, behind
    list = ''
    at = 1
    do while (at > 0 .and. len(messages) > 0)
      call next_line(messages, at, first, last)
      line = messages(first:last)
      behind = behind_place(line)
      if (behind > 0) then
        line = line(:behind)//'error: '//line(behind + 1:)
      else if (index(line, 'x_') == 1 .and. verify(line(3:), 'abcdefghijklmnopqrstuvwxyz_'//digits) == 0) then
        line = 'ffc: error: the runtime library has no '//line
      end if
      list = list//line//end_of_line
    end do
  end function with_errors_marked

  pure integer function behind_place(line) result(at)          ! the blank behind it, 0 if the line begins with none
    character(len=*), intent(in) :: line
    integer :: part, length
    at = index(line, ':')
    do part = 1, 2
      if (at == 0) return
      length = verify(line(at + 1:)//' ', digits) - 1
      if (line(min(at + length + 1, len(line)):min(at + length + 1, len(line))) /= ':') length = -at - 1
      at = at + length + 1
    end do
    if (at == 0) return
    at = merge(at + 1, 0, line(min(at + 1, len(line)):min(at + 1, len(line))) == ' ')
  end function behind_place

  !> Of fortcheck --strict: what is wrong each time. What is only not proven is counted, or shown too with shows_all
  function warnings_of_check(report, shows_all) result(list)
    character(len=*), intent(in) :: report
    logical, intent(in) :: shows_all
    character(len=:), allocatable :: list, line, rule
    logical :: is_kept
    integer :: at, first, last, mark, unproven
    list = ''
    is_kept = .false.
    unproven = 0
    at = 1
    do while (at > 0 .and. len(report) > 0)
      call next_line(report, at, first, last)
      line = report(first:last)
      mark = mark_of_finding(line)
      if (mark > 0) then
        rule = ''
        if (line(len(line):) == ']') rule = line(index(line, '[', back=.true.) + 1:len(line) - 1)
        is_kept = index(line, ': error: ') > 0
        select case (rule)
        case ('leak', 'data-race', 'dangling-pointer', 'never-set')
          is_kept = .true.
        case ('aliasing')
          if (index(line, ': perhaps ') == 0) is_kept = .true.
        end select
        if (.not. is_kept .and. (rule == 'not-proven' .or. rule == 'unsafe' .or. rule == 'missing-case' .or. rule == 'aliasing')) then
          unproven = unproven + 1
          is_kept = shows_all
        end if
        line = line(:mark - 1)//': warning: '//line(mark + len(': error: ') + merge(1, 0, line(mark + 2:mark + 2) == 'a'):)
      end if
      if (is_kept) list = list//line//end_of_line
    end do
    if (unproven > 0 .and. .not. shows_all) list = list//'ffc: '//number_text(unproven)// &
      ' place(s) not proven to be right, -Wstrict lists them'//end_of_line
  end function warnings_of_check

  pure integer function mark_of_finding(line) result(at)       ! NAME:LINE: error: or advice:, 0 for other lines
    character(len=*), intent(in) :: line
    integer :: advice
    at = index(line, ': error: ')
    advice = index(line, ': advice: ')
    if (at == 0 .or. advice > 0 .and. advice < at) at = advice
    if (at < 3) then
      at = 0
    else if (line(1:1) == ' ' .or. verify(line(at - 1:at - 1), digits) > 0) then
      at = 0
    end if
  end function mark_of_finding

  !> Of fortcheck for the whole program. Each finding has two more lines. What fortcheck cannot read is left out
  function warnings_of_program(report) result(list)
    character(len=*), intent(in) :: report
    character(len=:), allocatable :: list, line
    integer :: at, first, last, mark, more
    list = ''
    more = 0
    at = 1
    do while (at > 0 .and. len(report) > 0)
      call next_line(report, at, first, last)
      line = report(first:last)
      if (more > 0) then
        more = more - 1
      else
        mark = index(line, ': error: ')
        if (mark == 0 .or. index(line, ': error: unexpected (') > 0) cycle
        line = line(:mark - 1)//': warning: '//line(mark + len(': error: '):)
        more = 2
      end if
      list = list//line//end_of_line
    end do
  end function warnings_of_program

end module message_texts
